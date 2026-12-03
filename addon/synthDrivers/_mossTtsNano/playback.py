"""Adjust the initial PCM buffer to the amount of audio the engine can produce."""

import time

from .engine import FRAME_BYTES, SAMPLE_RATE

MODES = ("auto", "fast", "smooth")
BYTES_PER_SECOND = SAMPLE_RATE * FRAME_BYTES


def _seconds_ahead(mode, duration, ratio):
	if mode == "fast":
		return 0.08
	base, limit = (0.50, 2.8) if mode == "smooth" else (0.12, 1.8)
	# If producing one second of audio takes longer than one second, preserve
	# enough of a lead for the rest of the estimated speech duration.
	lead = duration * (1 - 1 / max(1.0, ratio))
	return min(limit, base + lead)


def buffered(chunks, mode, text, rate, rtf, cancel):
	offset = (rate - 50) / 50
	speed = 0.5 ** -offset if offset < 0 else 3.0 ** offset
	duration = min(8.0, max(0.4, len(text) / (17 * speed)))
	ratio = rtf * speed
	initial = bytearray()
	started = False
	first_at = 0
	first_size = 0
	for chunk in chunks:
		if cancel.is_set():
			return
		if started:
			yield chunk
		else:
			now = time.monotonic()
			if not initial:
				first_at, first_size = now, len(chunk)
			initial.extend(chunk)
			following = (len(initial) - first_size) / BYTES_PER_SECOND
			if following >= 0.16 and mode != "fast":
				ratio = max(rtf * speed, (now - first_at) / following)
			if len(initial) >= _seconds_ahead(mode, duration, ratio) * BYTES_PER_SECOND:
				yield bytes(initial)
				initial.clear()
				started = True
	if initial and not cancel.is_set():
		yield bytes(initial)
