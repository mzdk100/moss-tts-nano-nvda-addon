"""Published reference audio from OpenMOSS's Nano and Nano Reader projects."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

from . import voice_data_dir
from .languages import supported_language
from .voices import AUDIO_SUFFIXES, MAX_AUDIO_BYTES, audio_suffix, install_audio, read_json, write_json

SPACE = "OpenMOSS-Team/MOSS-TTS-Nano"
SOURCES = (SPACE, "MOSS-TTS-Nano", "MOSS-TTS-Nano-Reader")
READER_METADATA = "https://raw.githubusercontent.com/OpenMOSS/MOSS-TTS-Nano-Reader/main/assets/voice_browser_metadata.json"
_SNAPSHOT = Path(__file__).with_name("voice_catalog.json")
_AUDIO_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.(?:wav|mp3|flac)", re.IGNORECASE)


@dataclass(frozen=True)
class Reference:
	filename: str
	name: str
	language: str | None
	source: str
	digest: str
	folder: str = "assets/audio"

	@property
	def key(self):
		return f"openmoss:{self.filename}"

	@property
	def url(self):
		path = f"{self.folder}/{quote(self.filename)}"
		if self.source == SPACE:
			return f"https://huggingface.co/spaces/{SPACE}/resolve/main/{path}"
		return f"https://raw.githubusercontent.com/OpenMOSS/{self.source}/main/{path}"


def _read_url(url, maximum_size):
	if urlsplit(url).scheme.lower() != "https":
		raise ValueError("An HTTPS address is required.")
	request = Request(url, headers={"User-Agent": "MOSS-TTS-Nano-NVDA"})
	with urlopen(request, timeout=12) as response:
		if urlsplit(response.geturl()).scheme.lower() != "https":
			raise ValueError("The reference redirected to an insecure address.")
		data = response.read(maximum_size + 1)
	if len(data) > maximum_size:
		raise ValueError("The download exceeds the supported size.")
	return data


def _read_remote_json(url):
	return json.loads(_read_url(url, 2 * 1024 * 1024))


def _sources():
	snapshot = read_json(_SNAPSHOT, {})
	cached = _cache().get("sources", {})
	return {**snapshot, **cached} if isinstance(cached, dict) else snapshot


def _cache():
	data = read_json(voice_data_dir() / "catalog.json", {})
	return data if isinstance(data, dict) else {}


def _references(sources):
	references = {}
	for source in SOURCES:
		for entry in sources.get(source, ()):
			try:
				ref = Reference(**entry)
			except TypeError:
				continue
			if (
				ref.source == source
				and ref.folder in {"assets/audio", "asserts/audio"}
				and isinstance(ref.filename, str)
				and _AUDIO_NAME.fullmatch(ref.filename)
			):
				references[ref.filename] = ref
	return references


def cached_references():
	return _references(_sources())


def _source_items(source):
	if source == SPACE:
		items = _read_remote_json(f"https://huggingface.co/api/spaces/{SPACE}/tree/main?recursive=true")
		for item in items:
			if item["type"] == "file":
				folder, _, name = item["path"].rpartition("/")
				if folder in {"assets/audio", "asserts/audio"}:
					lfs = item.get("lfs")
					yield name, folder, item["size"], lfs["oid"] if lfs else item["oid"]
	else:
		items = _read_remote_json(f"https://api.github.com/repos/OpenMOSS/{source}/contents/assets/audio")
		for item in items:
			if item["type"] == "file":
				yield item["name"], "assets/audio", item["size"], item["sha"]


def refresh(*, force=False):
	path = voice_data_dir() / "catalog.json"
	cached = _cache()
	sources = _sources()
	if not force and time.time() - cached.get("checked", 0) < 86400:
		return _references(sources), ()
	errors = []
	try:
		names = {row["audio_file"]: row["voice"] for row in _read_remote_json(READER_METADATA)}
	except (OSError, ValueError, TypeError, KeyError):
		names = {}
	names["jp_1.mp3"] = "Sakura"
	for source in SOURCES:
		try:
			previous_names = {row["filename"]: row["name"] for row in sources.get(source, ())}
			refs = []
			for filename, folder, size, digest in _source_items(source):
				if (
					_AUDIO_NAME.fullmatch(filename)
					and 12 <= size <= MAX_AUDIO_BYTES
					and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", digest)
				):
					language = supported_language(filename.split("_", 1)[0])
					name = names.get(filename, previous_names.get(filename, Path(filename).stem))
					refs.append(Reference(filename, name, language, source, digest, folder))
			sources[source] = [asdict(ref) for ref in refs]
		except (OSError, ValueError, TypeError, KeyError):
			errors.append(source)
	if len(errors) < len(SOURCES):
		write_json(path, {"checked": time.time() if not errors else 0, "sources": sources})
	return _references(sources), tuple(errors)


@contextmanager
def temporary_audio(url, digest=None):
	suffix = Path(unquote(urlsplit(url).path)).suffix.lower()
	if suffix not in AUDIO_SUFFIXES:
		raise ValueError("The address must point to a WAV, MP3 or FLAC reference.")
	data = _read_url(url, MAX_AUDIO_BYTES)
	if digest:
		if len(digest) == 64:
			actual = hashlib.sha256(data).hexdigest()
		else:
			actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
		if actual != digest:
			raise ValueError("The reference changed on the server. Refresh the voice list and try again.")
	with tempfile.TemporaryDirectory() as temporary:
		# Some upstream references have a .wav filename but contain FLAC or MP3.
		path = Path(temporary) / ("reference" + audio_suffix(data[:12]))
		path.write_bytes(data)
		yield path


def install_reference(reference):
	with temporary_audio(reference.url, reference.digest) as path:
		return install_audio(path, reference.name, reference.language, key=reference.key, reference=reference.filename)
