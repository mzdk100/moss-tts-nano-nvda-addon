"""Select the best local inference device once and reuse the result."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import globalVars
from logHandler import log

from . import NATIVE_DIR, load_native, runtime_path

_lock = threading.Lock()
_process_device = None
_process_rtf = 1.1
_activity = threading.Condition()
_active_requests = 0
_idle_since = time.monotonic()
_running_calibration = None
_MIN_IDLE_SECONDS = 12.0


@contextmanager
def model_activity():
	"""Pause benchmark inference while speech or preview needs the model."""
	global _active_requests, _idle_since
	with _activity:
		_active_requests += 1
		if _running_calibration is not None:
			_running_calibration._interrupt()
	try:
		yield
	finally:
		with _activity:
			_active_requests -= 1
			_idle_since = time.monotonic()
			_activity.notify_all()


def _cache_path():
	return Path(globalVars.appArgs.configPath) / "mossTtsNano_device.json"


def _devices():
	has_cuda = runtime_path("cuda:0").is_file()
	return dict(load_native().inference_devices(has_cuda))


def _key(models, devices):
	return {
		"version": load_native().__version__,
		"processor": os.environ.get("PROCESSOR_IDENTIFIER"),
		"threads": os.cpu_count(),
		"devices": devices,
		"models": [str(path) for path in models],
	}


def _cached_result(models, devices):
	try:
		record = json.loads(_cache_path().read_text(encoding="utf-8"))
		if record["key"] == _key(models, devices) and record["device"] in devices:
			_score(record)
			return record
	except (OSError, ValueError, TypeError, KeyError):
		pass
	return None


def _save_device(models, devices, result):
	path = _cache_path()
	with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
		temporary = Path(file.name)
	try:
		temporary.write_text(
			json.dumps({"key": _key(models, devices), **result}),
			encoding="utf-8",
		)
		temporary.replace(path)
	finally:
		temporary.unlink(missing_ok=True)


def device_for_process(models):
	global _process_device, _process_rtf
	with _lock:
		if _process_device is None:
			devices = _devices()
			result = _cached_result(models, devices)
			if result:
				_process_device = result["device"]
				_process_rtf = result["rtf"]
			else:
				# Calibration can still be running when the synth is first selected.
				_process_device = next((name for name in devices if name.startswith("cuda:")), next(iter(devices)))
				log.info("MOSS-TTS-Nano calibration pending. Using %s for this NVDA session.", devices[_process_device])
		return _process_device


def playback_rtf():
	return _process_rtf


def _score(result):
	rtf = result["rtf"]
	first_ms = result["first_ms"]
	if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in (rtf, first_ms)):
		raise ValueError("Invalid benchmark timings")
	# Estimate the startup delay needed to play two seconds of generated audio.
	# A minor deficit in sustained throughput can be covered by prebuffering.
	return (first_ms + 2000 * max(0, rtf - 1), rtf)


class Calibration:
	def __init__(self, models):
		self._models = models
		self._stopped = False
		self._process = None
		self._interrupted = False
		threading.Thread(target=self._run, name="mossTtsNanoCalibration", daemon=True).start()

	def stop(self):
		with _activity:
			self._stopped = True
			self._interrupt()
			_activity.notify_all()

	def _interrupt(self):
		if self._process is not None and not self._interrupted:
			self._interrupted = True
			try:
				self._process.terminate()
			except OSError:
				log.debug("Could not interrupt MOSS-TTS-Nano benchmark", exc_info=True)

	def _measure_once(self, device):
		global _running_calibration
		with _activity:
			while not self._stopped:
				wait = _MIN_IDLE_SECONDS - (time.monotonic() - _idle_since)
				if not _active_requests and _running_calibration is None and wait <= 0:
					break
				_activity.wait(timeout=None if _active_requests or _running_calibration is not None else wait)
			if self._stopped:
				return None, False
			process = subprocess.Popen(
				[NATIVE_DIR / "moss_tts_nano_calibrate.exe", *self._models, runtime_path(device), device],
				stdout=subprocess.PIPE,
				stderr=subprocess.PIPE,
				encoding="utf-8",
				errors="replace",
				creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
			)
			self._process = process
			self._interrupted = False
			_running_calibration = self
		try:
			output, errors = process.communicate(timeout=120)
		except subprocess.TimeoutExpired:
			process.kill()
			process.communicate()
			raise
		finally:
			with _activity:
				interrupted = self._interrupted
				self._process = None
				_running_calibration = None
				_activity.notify_all()
		if self._stopped or interrupted:
			return None, interrupted and not self._stopped
		if process.returncode:
			raise RuntimeError(errors.strip() or f"Benchmark exited with code {process.returncode}")
		result = json.loads(output)
		if result["device"] != device:
			raise ValueError("Benchmark returned a different device")
		return result, False

	def _measure(self, device):
		while True:
			result, retry = self._measure_once(device)
			if not retry:
				return result

	def _run(self):
		try:
			devices = _devices()
			if _cached_result(self._models, devices):
				return
			results = {}
			ordered = sorted(devices, key=lambda device: not device.startswith("cuda:"))
			for device in ordered:
				name = devices[device]
				try:
					result = self._measure(device)
					if result is None:
						return
					_score(result)
					results[device] = result
					log.info("MOSS-TTS-Nano %s (%s) %.0f ms to PCM, RTF %.2f", name, device, result["first_ms"], result["rtf"])
				except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.TimeoutExpired):
					log.warning("MOSS-TTS-Nano could not benchmark %s (%s)", name, device, exc_info=True)
			if results and not self._stopped:
				selected = min(results, key=lambda device: _score(results[device]))
				_save_device(self._models, devices, results[selected])
				log.info("MOSS-TTS-Nano automatic selection: %s (%s)", devices[selected], selected)
		except Exception:
			log.error("MOSS-TTS-Nano calibration failed", exc_info=True)
