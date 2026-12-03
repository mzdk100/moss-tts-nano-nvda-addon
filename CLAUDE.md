# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An NVDA screen-reader speech synthesizer add-on. A Rust/pyo3 native module wraps the
`moss-tts-nano` streaming TTS engine (ONNX Runtime) and exposes it to NVDA's embedded
CPython. The entire design goal is **true frame-by-frame streaming**: PCM chunks are
fed to NVDA's player as each frame is decoded, so speech starts ~200–250 ms after a key
press instead of after the whole utterance synthesizes.

Target platform is narrow and non-negotiable: **Windows x86-64, NVDA 2026.1+ (CPython
3.13, 64-bit)**. ONNX Runtime ships no 32-bit binaries, so older 32-bit NVDA is unsupported.

## Commands

```bash
# Build the native extension and benchmark executable and package for offline use
python tools/buildAddon.py --build --with-models .
python tools/buildAddon.py --build --with-models . --with-cuda

# Smoke test — exercises streaming + rate/pitch/volume WITHOUT NVDA (needs 64-bit Python 3.13)
python tools/smoke_test.py \
    --native-dir target/smoke/synthDrivers/_mossTtsNano \
    --model-dir F:/moss-tts-nano/models/MOSS-TTS-Nano-100M-ONNX \
    --codec-dir F:/moss-tts-nano/models/MOSS-Audio-Tokenizer-Nano-ONNX
```

There is no unit-test suite; `tools/smoke_test.py` is the only automated check. It asserts
the first chunk arrives well before the last (streaming is real) and that the rate setter
changes audio duration. Use it after any change to the Rust audio/streaming path.

Extract a built package to `target/smoke` for direct access to the extension,
runtime DLLs and benchmark executable. The smoke test accepts an explicit
device for comparing CPU, DirectML and CUDA.

## Architecture

Data flows across a Rust/Python boundary and three threads. Read `src/engine.rs` and
`addon/synthDrivers/moss_tts_nano.py` together — they are two ends of the same pipeline.

```
NVDA speak(seq) ─▶ Python worker thread (mossTtsNanoSynth)
                     for each text segment between IndexCommands:
                       for chunk in engine.speak(text):   # native streaming iterator
                         WavePlayer.feed(chunk)           # mono 16-bit PCM @ 48 kHz
                       fire synthIndexReached / synthDoneSpeaking
                     │  (cross the FFI boundary)
                     ▼
              moss_tts_nano_native.pyd  (Rust / pyo3)
                     Rust worker thread owns MossTtsNano + current-thread tokio RT
                     synth_stream ─▶ Pipeline(rate/pitch/volume) ─▶ downmix ─▶ i16 bytes
                     │  chunks crossbeam-channel'd back to the iterator
                     ▼
              AudioStream.__next__  (blocks on recv with GIL released)
```

### Rust side (`src/`)

- **`lib.rs`** — pyo3 module `moss_tts_nano_native` exporting `TtsEngine` and `AudioStream`.
- **`engine.rs`** — `TtsEngine` is the Python handle. It does **no inference itself**; it
  owns a dedicated worker thread (`worker_main`) that holds the `MossTtsNano` engine plus a
  current-thread tokio runtime. Python calls send `Command`s (Speak / SetVoice / Shutdown)
  over a crossbeam channel. `speak()` returns immediately with an `AudioStream`; the worker
  drives `synth_stream` and pushes processed chunks into a **bounded** channel
  (`CHUNK_QUEUE = 32`) — the bound is intentional backpressure that keeps the worker close
  to real time. `Command::SetVoice` switches voice **in place** via `apply_voice` →
  `MossTtsNano::set_voice` (preset, instant) or `set_prompt_audio` (clone, ~one codec-encode
  pass); the ONNX sessions stay loaded. It no longer rebuilds the engine.
- **`stream.rs`** — `AudioStream`, a Python iterator. `__next__` blocks on `recv()` **with
  the GIL released** (`py.detach`) so NVDA's other Python threads keep running during
  inference. Channel close = `StopIteration`. Dropping or `close()`-ing the iterator sets
  the cancel flag (barge-in).
- **`audio.rs`** — `Pipeline` post-processing per utterance: downmix engine stereo→mono,
  apply rate/pitch/volume via `voxudio::SonicStream`, quantize f32→LE i16 bytes. When params
  are neutral the Sonic stage is **bypassed** to keep first-packet latency minimal.

Engine output is hard-coded **48 kHz stereo** (`ENGINE_CHANNELS`, `SAMPLE_RATE` in
`audio.rs`) because `moss-tts-nano` does not expose its rate/channels; the crate documents
these values. If the engine changes them, those constants must change.

### Python side (`addon/`)

- **`synthDrivers/moss_tts_nano.py`** — the NVDA `SynthDriver`. Its own worker thread drains
  a queue of `_Job`s. A speech sequence is parsed into ordered ops (`text` / `break` /
  `index`); each text op opens a native `AudioStream` and feeds chunks to `nvwave.WavePlayer`.
  The driver starts model loading on a background thread. The shared engine stays loaded
  for speech and previews. The playback buffer covers brief gaps in synthesis.
  Each `_Job` has its **own** `threading.Event` cancel flag so cancelling one utterance can
  never affect another. `index` ops feed one inaudible sample with an `onDone` callback so
  `synthIndexReached` fires exactly when prior audio finishes playing. `cancel()` (barge-in)
  sets the active job's flag, clears the queue, signals the native worker and stops the player.
- **`synthDrivers/_mossTtsNano/`** — container package for the compiled `.pyd`. The **leading
  underscore is load-bearing**: NVDA's `getSynthList()` skips names starting with `_`, so the
  raw extension is not mistaken for a synth driver. `engine.py` coordinates native requests,
  `voices.py` keeps presets and local references, and `catalog.py` refreshes OpenMOSS references.
- **`globalPlugins/mossTtsNanoVoices/`** — the voice manager under NVDA's Tools menu. It
  lists built-in, installed and downloadable voices. Preview synthesis shares the live engine.
  Local references and the catalog cache live in `mossTtsNanoVoices` in NVDA's profile directory.

### Model resolution

The driver searches for the two ONNX model sub-dirs (`MOSS-TTS-Nano-100M-ONNX`,
`MOSS-Audio-Tokenizer-Nano-ONNX`) in priority order (see `model_dirs` in
`synthDrivers/_mossTtsNano/__init__.py`): bundled `synthDrivers/models/`, `$MOSS_TTS_NANO_MODELS`, a path written
into `mossTtsNano_models.txt` in the config dir, then `F:\moss-tts-nano\models` and `~/moss-tts-nano/models`.
`SynthDriver.check()` returns False (hiding the synth) if the native module or models are absent.
Models are gitignored and not committed.

## Conventions / gotchas

- The Python files indent with **tabs** (NVDA convention); Rust uses spaces. Match the file
  you're editing.
- ONNX Runtime loads from the add-on's private native directory. The package
  includes DirectML, with optional CUDA DLLs in a separate subdirectory.
- The first NVDA startup runs the packaged calibration program in the background.
  The selected device is saved in the NVDA configuration directory.
- `installTasks.py` must **never import the native module or its DLLs** (NVDA guidance — keeping
  them loaded breaks uninstall). Keep it pure-Python housekeeping only.
- The version lives in two places that must stay in sync: `Cargo.toml` `version` and
  `addon/manifest.ini` `version` (the latter names the output `.nvda-addon`).
- NVDA rate/pitch (0–100) map to factors on a **log scale** (`map_log` in `engine.rs`), so 50
  is the geometric midpoint (1.0×). Volume is linear.
