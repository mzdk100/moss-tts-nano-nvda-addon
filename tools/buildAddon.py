"""Build an NVDA add-on and optionally embed both ONNX model directories."""

import argparse
import configparser
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent.parent
ADDON = ROOT / "addon"
TARGET = ROOT / "target"
NATIVE_DIR = "synthDrivers/_mossTtsNano"
NUGET = "https://api.nuget.org/v3-flatcontainer"
NVIDIA = "https://developer.download.nvidia.com/compute"


def _nuget(name, version, digest, members):
	filename = f"{name}.{version}.nupkg"
	return f"{NUGET}/{name}/{version}/{filename}", digest, members


def _nvidia(component, version, digest, libraries, sdk="cuda"):
	stem = f"{component}-windows-x86_64-{version}-archive"
	url = f"{NVIDIA}/{sdk}/redist/{component}/windows-x86_64/{stem}.zip"
	members = {f"{stem}/bin/{name}": f"{NATIVE_DIR}/cuda/{name}" for name in libraries}
	members[f"{stem}/LICENSE"] = f"licenses/NVIDIA-{component}.txt"
	return url, digest, members


RUNTIME_PACKAGES = (
	_nuget(
		"microsoft.ml.onnxruntime.directml", "1.24.4",
		"57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681",
		{
			"runtimes/win-x64/native/onnxruntime.dll": f"{NATIVE_DIR}/onnxruntime.dll",
			"runtimes/win-x64/native/onnxruntime_providers_shared.dll": f"{NATIVE_DIR}/onnxruntime_providers_shared.dll",
			"LICENSE": "licenses/ONNX-Runtime.txt",
			"ThirdPartyNotices.txt": "licenses/ONNX-Runtime-ThirdPartyNotices.txt",
		},
	),
	_nuget(
		"microsoft.ai.directml", "1.15.4",
		"4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9",
		{
			"bin/x64-win/DirectML.dll": f"{NATIVE_DIR}/DirectML.dll",
			"LICENSE.txt": "licenses/DirectML.txt",
			"LICENSE-CODE.txt": "licenses/DirectML-Code.txt",
			"ThirdPartyNotices.txt": "licenses/DirectML-ThirdPartyNotices.txt",
		},
	),
)
CUDA_PACKAGES = (
	_nuget(
		"microsoft.ml.onnxruntime.gpu.windows", "1.24.4",
		"e897a13d318483e71e1eef91005634846201ab50bc6a582ae913dc5a6ccc0240",
		{
			**{
				f"runtimes/win-x64/native/{name}": f"{NATIVE_DIR}/cuda/{name}"
				for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll")
			},
			"LICENSE": "licenses/ONNX-Runtime-CUDA.txt",
			"ThirdPartyNotices.txt": "licenses/ONNX-Runtime-CUDA-ThirdPartyNotices.txt",
		},
	),
	_nvidia(
		"cuda_cudart", "12.8.90",
		"4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b",
		("cudart64_12.dll",),
	),
	_nvidia(
		"libcublas", "12.8.4.1",
		"57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa",
		("cublas64_12.dll", "cublasLt64_12.dll"),
	),
	_nvidia(
		"libcufft", "11.3.3.83",
		"cc6e0ba958cf23387b462017a24464c72bd901549046133f3d1ebcc3d7444c90",
		("cufft64_11.dll",),
	),
	_nvidia(
		"cudnn", "9.10.2.21_cuda12",
		"c1a4567d822ebda7373fa1f19255dff4942302de741f830160b6c7d1fb31af23",
		(
			"cudnn64_9.dll", "cudnn_cnn64_9.dll", "cudnn_graph64_9.dll",
			"cudnn_ops64_9.dll", "cudnn_heuristic64_9.dll",
			"cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
		),
		sdk="cudnn",
	),
)
MODEL_FILES = {
	"MOSS-TTS-Nano-100M-ONNX": (
		"browser_poc_manifest.json",
		"tts_browser_onnx_meta.json",
		"tokenizer.model",
		"moss_tts_prefill.onnx",
		"moss_tts_decode_step.onnx",
		"moss_tts_global_shared.data",
		"moss_tts_local_fixed_sampled_frame.onnx",
		"moss_tts_local_cached_step.onnx",
		"moss_tts_local_shared.data",
	),
	"MOSS-Audio-Tokenizer-Nano-ONNX": (
		"codec_browser_onnx_meta.json",
		"moss_audio_tokenizer_encode.onnx",
		"moss_audio_tokenizer_encode.data",
		"moss_audio_tokenizer_decode_step.onnx",
		"moss_audio_tokenizer_decode_shared.data",
	),
}


def _read_manifest():
	cp = configparser.ConfigParser(interpolation=None)
	cp.read_string("[m]\n" + (ADDON / "manifest.ini").read_text(encoding="utf-8"))
	return cp["m"]["name"].strip(), cp["m"]["version"].strip()


def _cargo_build():
	env = dict(os.environ, PYO3_BUILD_EXTENSION_MODULE="1")
	env.setdefault("PYO3_PYTHON", sys.executable)
	subprocess.check_call(["cargo", "build", "--release", "--locked"], cwd=ROOT, env=env)


def _sha256(path):
	with path.open("rb") as file:
		return hashlib.file_digest(file, "sha256").hexdigest()


def _runtime_package(url, digest):
	cache = TARGET / "redistributables"
	cache.mkdir(parents=True, exist_ok=True)
	filename = url.rsplit("/", 1)[-1]
	path = cache / filename
	if path.is_file() and _sha256(path) == digest:
		return path
	print(f"Downloading {filename}", flush=True)
	with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
		temporary = Path(file.name)
	try:
		with urlopen(url, timeout=90) as response, temporary.open("wb") as file:
			shutil.copyfileobj(response, file, 1024 * 1024)
		if _sha256(temporary) != digest:
			raise ValueError(f"{filename} failed SHA-256 verification")
		temporary.replace(path)
	finally:
		temporary.unlink(missing_ok=True)
	return path


def _model_files(root):
	for folder, filenames in MODEL_FILES.items():
		model_dir = root / "models" / folder
		for name in filenames:
			path = model_dir / name
			if not path.is_file() or path.stat().st_size == 0:
				raise FileNotFoundError(f"Missing model file: {path}")
			yield path, f"synthDrivers/models/{folder}/{name}"
		for name in ("README.md", "LICENSE", "NOTICE"):
			path = model_dir / name
			if path.is_file():
				yield path, f"synthDrivers/models/{folder}/{name}"


def _zip_addon(name, version, native, calibrator, models, packages, with_cuda):
	dist = ROOT / "dist"
	dist.mkdir(exist_ok=True)
	suffix = "-cuda" if with_cuda else ""
	out = dist / f"{name}-{version}{suffix}.nvda-addon"
	with tempfile.NamedTemporaryFile(dir=dist, suffix=".tmp", delete=False) as file:
		temporary = Path(file.name)
	try:
		with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
			for path in sorted(ADDON.rglob("*")):
				relative = path.relative_to(ADDON)
				if not path.is_file() or path.suffix.lower() in {".dll", ".exe", ".pyd", ".pyc", ".pyo"}:
					continue
				if relative.parts[:2] == ("synthDrivers", "models"):
					continue
				archive.write(path, relative.as_posix())
			archive.write(native, f"{NATIVE_DIR}/moss_tts_nano_native.pyd")
			archive.write(calibrator, f"{NATIVE_DIR}/moss_tts_nano_calibrate.exe")
			for path, members in packages:
				with zipfile.ZipFile(path) as package:
					for source, destination in members.items():
						with package.open(source) as source_file, archive.open(destination, "w") as member:
							shutil.copyfileobj(source_file, member, 1024 * 1024)
			for path, entry in models:
				archive.write(path, entry)
		temporary.replace(out)
	finally:
		temporary.unlink(missing_ok=True)
	print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--build", action="store_true", help="build the native extension with Cargo")
	parser.add_argument("--with-models", type=Path, metavar="DIR",
		help="bundle both model directories from DIR/models for offline installation")
	parser.add_argument("--with-cuda", action="store_true", help="bundle CUDA for NVIDIA alongside DirectML")
	args = parser.parse_args()

	models = list(_model_files(args.with_models)) if args.with_models else []
	if args.build:
		_cargo_build()
	native = TARGET / "release" / "moss_tts_nano_native.dll"
	calibrator = TARGET / "release" / "moss_tts_nano_calibrate.exe"
	if not native.is_file() or not calibrator.is_file():
		parser.error("Missing native binaries. Run again with --build.")
	specs = RUNTIME_PACKAGES + (CUDA_PACKAGES if args.with_cuda else ())
	packages = [(_runtime_package(url, digest), members) for url, digest, members in specs]
	_zip_addon(*_read_manifest(), native, calibrator, models, packages, args.with_cuda)


if __name__ == "__main__":
	main()
