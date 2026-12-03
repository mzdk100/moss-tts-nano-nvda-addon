"""MOSS presets and locally installed audio references."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from uuid import uuid4
from zipfile import ZipFile

from . import voice_data_dir
from .languages import supported_language

DEFAULT_PRESET = "Junhao"
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac"}
MAX_AUDIO_BYTES = 32 * 1024 * 1024
_store_lock = threading.Lock()


@dataclass(frozen=True)
class Voice:
	key: str
	name: str
	language: str | None = None
	preset: str | None = None
	audio: Path | None = None
	reference: str | None = None


def read_json(path, default):
	try:
		return json.loads(path.read_text(encoding="utf-8-sig"))
	except (OSError, ValueError):
		return default


def write_json(path, data):
	path.parent.mkdir(parents=True, exist_ok=True)
	with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
		temporary = Path(file.name)
	try:
		temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
		temporary.replace(path)
	finally:
		temporary.unlink(missing_ok=True)


@lru_cache(maxsize=4)
def _read_presets(manifest, modified):
	presets = {}
	for item in read_json(manifest, {}).get("builtin_voices", ()):
		name = item["voice"]
		reference = item.get("audio_file", "")
		language = supported_language(reference.split("_", 1)[0])
		presets[name] = Voice(name, name, language, preset=name, reference=reference)
	return presets


def presets(models):
	if models:
		manifest = models[0] / "browser_poc_manifest.json"
		try:
			return _read_presets(manifest, manifest.stat().st_mtime_ns)
		except (OSError, TypeError, KeyError, AttributeError):
			pass
	return {}


def _index():
	directory = voice_data_dir()
	current = read_json(directory / "voices.json", None)
	if isinstance(current, dict):
		return current
	legacy = read_json(directory / "legacy-voices.json", None)
	if legacy is None:
		legacy = read_json(directory.parent / "mossTtsNano_voices.json", {})
	entries = legacy.get("voices", ()) if isinstance(legacy, dict) else ()
	if not isinstance(entries, list):
		return {}
	return {
		f"clone:{item['name']}": {"name": item["name"], "audio": item["wav"]}
		for item in entries
		if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("wav"), str)
	}


def installed(models):
	directory = voice_data_dir()
	result = dict(presets(models))
	for key, item in _index().items():
		if not isinstance(item, dict) or not item.get("name") or not isinstance(item.get("audio"), str):
			continue
		path = directory / item["audio"]
		if path.is_file():
			result[key] = Voice(key, item["name"], item.get("language"), audio=path, reference=item.get("reference"))
	return result


def audio_suffix(header):
	if header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE":
		return ".wav"
	if header.startswith(b"fLaC"):
		return ".flac"
	if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0):
		return ".mp3"
	raise ValueError("The reference must contain WAV, MP3 or FLAC audio.")


def check_audio(path):
	if path.suffix.lower() not in AUDIO_SUFFIXES:
		raise ValueError("Expected a WAV, MP3 or FLAC reference.")
	if not 12 <= path.stat().st_size <= MAX_AUDIO_BYTES:
		raise ValueError("The reference audio is empty or larger than 32 MB.")
	with path.open("rb") as file:
		return audio_suffix(file.read(12))


def install_audio(path, name, language, *, key=None, reference=None):
	suffix = check_audio(path)
	name = name.strip()
	if not name:
		raise ValueError("A voice name is required.")
	directory = voice_data_dir()
	directory.mkdir(parents=True, exist_ok=True)
	key = key or f"clone:{uuid4().hex}"
	target = directory / f"{uuid4().hex}{suffix}"
	try:
		shutil.copyfile(path, target)
		with _store_lock:
			index = _index()
			old = index.get(key)
			index[key] = {"name": name, "language": language, "audio": target.name, "reference": reference}
			write_json(directory / "voices.json", index)
	except Exception:
		target.unlink(missing_ok=True)
		raise
	_remove_managed_audio(directory, old)
	return key


def import_file(path, name, language):
	if path.suffix.lower() != ".zip":
		return install_audio(path, name, language)
	with ZipFile(path) as archive, tempfile.TemporaryDirectory() as temporary:
		audio = [
			item for item in archive.infolist()
			if not item.is_dir() and Path(item.filename).suffix.lower() in AUDIO_SUFFIXES
		]
		if len(audio) != 1 or audio[0].file_size > MAX_AUDIO_BYTES:
			raise ValueError("A voice ZIP must contain one WAV, MP3 or FLAC reference of up to 32 MB.")
		metadata = {}
		for item in archive.infolist():
			if Path(item.filename).name == "voice.json" and item.file_size <= 16_384:
				metadata = json.loads(archive.read(item))
				if not isinstance(metadata, dict):
					raise ValueError("Invalid voice.json.")
				break
		clip = Path(temporary) / ("reference" + Path(audio[0].filename).suffix.lower())
		with archive.open(audio[0]) as source, clip.open("wb") as file:
			shutil.copyfileobj(source, file)
		name = name or metadata.get("name") or path.stem
		if not isinstance(name, str):
			raise ValueError("Invalid voice name.")
		return install_audio(clip, name, language or supported_language(metadata.get("language")))


def _remove_managed_audio(directory, entry):
	if isinstance(entry, dict) and isinstance(entry.get("audio"), str):
		name = entry["audio"]
		if Path(name).name == name and Path(name).stem.isalnum():
			try:
				(directory / name).unlink(missing_ok=True)
			except OSError:
				# The engine can still hold this file open while finishing a clone.
				pass


def remove_voice(key):
	directory = voice_data_dir()
	with _store_lock:
		index = _index()
		item = index.pop(key, None)
		write_json(directory / "voices.json", index)
	_remove_managed_audio(directory, item)
