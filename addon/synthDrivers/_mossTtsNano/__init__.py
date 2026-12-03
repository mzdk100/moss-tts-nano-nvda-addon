"""Model and native library locations shared by the driver and calibration."""

import os
from pathlib import Path

import globalVars

NATIVE_DIR = Path(__file__).resolve().parent
TTS_SUBDIR = "MOSS-TTS-Nano-100M-ONNX"
CODEC_SUBDIR = "MOSS-Audio-Tokenizer-Nano-ONNX"


def load_native():
	from . import moss_tts_nano_native

	return moss_tts_nano_native


def voice_data_dir():
	return Path(globalVars.appArgs.configPath) / "mossTtsNanoVoices"


def model_dirs():
	config_file = Path(globalVars.appArgs.configPath) / "mossTtsNano_models.txt"
	try:
		configured = config_file.read_text(encoding="utf-8").strip()
	except OSError:
		configured = None
	for root in (
		NATIVE_DIR.parent / "models",
		os.environ.get("MOSS_TTS_NANO_MODELS"),
		configured,
		Path("F:/moss-tts-nano/models"),
		Path.home() / "moss-tts-nano" / "models",
	):
		if not root:
			continue
		root = Path(root).resolve()
		tts, codec = root / TTS_SUBDIR, root / CODEC_SUBDIR
		if (tts / "browser_poc_manifest.json").is_file() and (codec / "codec_browser_onnx_meta.json").is_file():
			return tts, codec
	return None


def runtime_path(device):
	directory = NATIVE_DIR / "cuda" if device.startswith("cuda:") else NATIVE_DIR
	return directory / "onnxruntime.dll"
