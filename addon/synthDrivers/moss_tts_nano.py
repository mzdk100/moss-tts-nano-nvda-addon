# Copyright (C) 2026
# Licensed under the Apache License, Version 2.0.

"""Stream MOSS-TTS-Nano speech without loading the models on NVDA's main thread."""

from collections import OrderedDict, deque
from contextlib import closing
from dataclasses import dataclass, field
import threading

import addonHandler
import config
import languageHandler
import nvwave
from autoSettingsUtils.driverSetting import DriverSetting
from logHandler import log
from speech.commands import BreakCommand, CharacterModeCommand, IndexCommand, LangChangeCommand
from synthDriverHandler import SynthDriver as NVDASynthDriver, VoiceInfo, synthDoneSpeaking, synthIndexReached

from ._mossTtsNano import engine, load_native, model_dirs, playback, voices
from ._mossTtsNano.calibration import playback_rtf
from ._mossTtsNano.languages import SAMPLES, supported_language

addonHandler.initTranslation()


@dataclass
class _Job:
	operations: list
	voice: voices.Voice
	params: tuple[int, int, int]
	buffer: str
	cancel: threading.Event = field(default_factory=threading.Event)


class SynthDriver(NVDASynthDriver):
	name = "moss_tts_nano"
	description = "MOSS-TTS-Nano"
	supportedSettings = (
		NVDASynthDriver.LanguageSetting(),
		NVDASynthDriver.VoiceSetting(),
		NVDASynthDriver.RateSetting(),
		NVDASynthDriver.PitchSetting(),
		NVDASynthDriver.VolumeSetting(),
		DriverSetting("buffer", _("Playback &buffer"), defaultVal="auto"),
	)
	supportedCommands = {IndexCommand, CharacterModeCommand, BreakCommand, LangChangeCommand}
	supportedNotifications = {synthIndexReached, synthDoneSpeaking}
	_cache_availableVoices = False

	@classmethod
	def check(cls):
		try:
			load_native()
		except ImportError:
			log.warning("Could not import MOSS-TTS-Nano", exc_info=True)
			return False
		return model_dirs() is not None

	def __init__(self):
		super().__init__()
		self._models = model_dirs()
		if self._models is None:
			raise RuntimeError("The MOSS-TTS-Nano models could not be found.")
		self._rate = 50
		self._pitch = 50
		self._volume = 100
		self._language = ""
		self._buffer = "auto"
		self._voice = self._find_voice(voices.DEFAULT_PRESET)
		self._player = nvwave.WavePlayer(
			channels=1,
			samplesPerSec=engine.SAMPLE_RATE,
			bitsPerSample=8 * engine.FRAME_BYTES,
			outputDevice=config.conf["audio"]["outputDevice"],
		)
		self._condition = threading.Condition()
		self._pending = deque()
		self._active = None
		self._closed = False
		self._engine = engine.prepare(self._models)
		threading.Thread(target=self._worker_loop, name="mossTtsNanoSynth", daemon=True).start()

	def speak(self, speechSequence):
		operations = []
		text = []
		language = self._language

		def flush():
			joined = "".join(text).strip()
			if joined:
				operations.append(("text", joined))
			text.clear()

		for item in speechSequence:
			if isinstance(item, str):
				text.append(item)
			elif isinstance(item, LangChangeCommand):
				next_language = supported_language(item.lang) or self._language
				if next_language != language:
					flush()
					language = next_language
			elif isinstance(item, IndexCommand):
				flush()
				operations.append(("index", item.index))
			elif isinstance(item, BreakCommand):
				flush()
				operations.append(("break", item.time))
		flush()
		if not operations:
			synthDoneSpeaking.notify(synth=self)
			return
		job = _Job(operations, self._voice, (self._rate, self._pitch, self._volume), self._buffer)
		with self._condition:
			if not self._closed:
				self._pending.append(job)
				self._condition.notify()

	def _worker_loop(self):
		try:
			while True:
				with self._condition:
					self._condition.wait_for(lambda: self._pending or self._closed)
					if self._closed:
						break
					job = self._active = self._pending.popleft()
				try:
					self._run_job(job)
				except Exception:
					log.error("MOSS-TTS-Nano synthesis failed", exc_info=True)
				finally:
					with self._condition:
						self._active = None
					if not job.cancel.is_set():
						synthDoneSpeaking.notify(synth=self)
		finally:
			self._player.close()

	def _run_job(self, job):
		for kind, value in job.operations:
			if job.cancel.is_set():
				return
			if kind == "text":
				with closing(engine.speech_chunks(
					self._engine, value, job.voice, job.params, job.cancel, use_backup_voice=True
				)) as chunks:
					for chunk in playback.buffered(chunks, job.buffer, value, job.params[0], playback_rtf(), job.cancel):
						if job.cancel.is_set():
							return
						self._player.feed(chunk)
						if job.cancel.is_set():
							self._player.stop()
							return
			elif kind == "index":
				self._player.feed(
					bytes(engine.FRAME_BYTES),
					onDone=lambda index=value: self._notify_index(index, job.cancel),
				)
			elif value > 0:
				frames = int(engine.SAMPLE_RATE * value / 1000)
				self._player.feed(bytes(frames * engine.FRAME_BYTES))
		if not job.cancel.is_set():
			self._player.idle()

	def _notify_index(self, index, cancel):
		if not cancel.is_set():
			synthIndexReached.notify(synth=self, index=index)

	def cancel(self):
		with self._condition:
			self._pending.clear()
			if self._active is not None:
				engine.stop(self._active.cancel)
		self._player.stop()

	def pause(self, switch):
		self._player.pause(switch)

	def terminate(self):
		with self._condition:
			self._closed = True
			self._condition.notify_all()
		self.cancel()

	def _get_availableVoices(self):
		return OrderedDict(
			(key, VoiceInfo(key, voice.name, voice.language))
			for key, voice in voices.installed(self._models).items()
		)

	def _find_voice(self, key):
		available = voices.installed(self._models)
		return available.get(key) or available.get(voices.DEFAULT_PRESET) or next(iter(available.values()))

	def _get_voice(self):
		return self._voice.key

	def _set_voice(self, key):
		self._voice = self._find_voice(key)

	def _get_availableLanguages(self):
		languages = [
			(code, VoiceInfo(code, languageHandler.getLanguageDescription(code) or code, code))
			for code in SAMPLES
		]
		languages.sort(key=lambda item: item[1].displayName.casefold())
		return OrderedDict([("", VoiceInfo("", _("Automatic (from text)"))), *languages])

	def _get_language(self):
		return self._language

	def _set_language(self, value):
		self._language = supported_language(value) or ""

	def _get_availableBuffers(self):
		return OrderedDict(
			(key, VoiceInfo(key, label))
			for key, label in zip(playback.MODES, (_("Automatic"), _("Fast response"), _("Smooth playback")))
		)

	def _get_buffer(self):
		return self._buffer

	def _set_buffer(self, value):
		self._buffer = value if value in playback.MODES else "auto"

	def _get_rate(self):
		return self._rate

	def _set_rate(self, value):
		self._rate = max(0, min(100, int(value)))

	def _get_pitch(self):
		return self._pitch

	def _set_pitch(self, value):
		self._pitch = max(0, min(100, int(value)))

	def _get_volume(self):
		return self._volume

	def _set_volume(self, value):
		self._volume = max(0, min(100, int(value)))
