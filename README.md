# MOSS-TTS-Nano synthesizer add-on for NVDA

MOSS-TTS-Nano streams speech to NVDA as the model generates it. The add-on
supports cloned voices and NVDA's rate, pitch and volume controls. It uses
ONNX Runtime and a modified copy of the Rust engine pinned to version 0.1.1.
[Upstream engine source](https://github.com/mzdk100/moss-tts-nano/tree/1d85e5d994f939bd7ca903c58ce178bd3b388b11)

## Install

Open the `.nvda-addon` file with NVDA, restart NVDA, and choose **MOSS-TTS-Nano**
under **Settings → Speech → Synthesizer**. The prebuilt packages contain both
ONNX models and the inference runtime. Installation and speech synthesis work
offline.

The add-on requires Windows x86-64 and NVDA 2026.1 or later with CPython 3.13.
GPU inference requires a compatible graphics driver. DirectML supports
DirectX 12 GPUs from NVIDIA, AMD and Intel. The CUDA package also tests the
NVIDIA CUDA backend on supported devices.
[DirectML device support](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

## Automatic device selection

On the first NVDA startup after installation, the add-on benchmarks CPU and
the available hardware GPU adapters in a background process. It compares early
audio latency together with the time needed to buffer two seconds of speech.
Model loading and speech interrupt benchmarking, which retries when
the engine is idle. ONNX Runtime can execute operators that the GPU provider
does not support on the CPU.

The result is stored in the NVDA configuration directory. If you select the
synthesizer before the test finishes, the result applies automatically the
next time NVDA starts. A changed add-on version or detected device list triggers
a new comparison. NVDA's log records the selected device and timings.

The engine loads on a background thread and stays in memory during the NVDA
session. The CUDA backend keeps the model's attention cache on the GPU between
decoding steps. The automatic playback buffer adapts to the incoming audio,
and **Smooth playback** increases the buffer for slower devices or faster speech
rates. The first cold load still takes time before speech can start.

## Build from source

Use the x64 MSVC developer prompt, 64-bit Python 3.13, the Rust MSVC toolchain and
libclang (used by the audio library's C bindings). Download each model into the
matching folder under `models/`.

- `models/MOSS-TTS-Nano-100M-ONNX`. [OpenMOSS speech model](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX)
- `models/MOSS-Audio-Tokenizer-Nano-ONNX`. [OpenMOSS audio tokenizer](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX)

```powershell
python tools/buildAddon.py --build --with-models .
python tools/buildAddon.py --build --with-models . --with-cuda
```

Both commands produce installable files in `dist/`. The second also bundles
the NVIDIA runtime and produces a filename ending in `-cuda.nvda-addon`.
The build script verifies runtime downloads against pinned SHA-256 checksums.

## Smoke test

Extract a built package to `target/smoke`. The smoke test imports its Python
extension and synthesizes PCM from its bundled models. Repeat it with
`--device directml:0` or `--device cuda:0` on a compatible machine.

```powershell
python tools/smoke_test.py --native-dir target/smoke/synthDrivers/_mossTtsNano `
    --model-dir target/smoke/synthDrivers/models/MOSS-TTS-Nano-100M-ONNX `
    --codec-dir target/smoke/synthDrivers/models/MOSS-Audio-Tokenizer-Nano-ONNX
```

The packaged benchmark executable takes the speech model directory, codec
directory, absolute path to the device's `onnxruntime.dll`, and the device name.
It reports model load time, first PCM latency and real-time factor (generation
time divided by audio duration). A factor below 1.0 is faster than playback.

## Settings, voices and language

Open **NVDA menu → Tools → MOSS-TTS-Nano settings and voices**. Select a language
for NVDA and the spoken preview, select a voice, and press **Preview** or
**Use in NVDA**. The language and voice controls also appear in NVDA's Speech
settings when MOSS-TTS-Nano is active.

The Nano model infers how to pronounce the supplied text. The language setting
provides NVDA's text-processing language and selects the preview phrase.
Explicit NVDA language changes start a new segment of synthesis, and the same
voice can be used across languages. Listen to a short sample in any language
enumerated by OpenMOSS, including Swedish. [Supported languages](https://github.com/OpenMOSS/MOSS-TTS-Nano#supported-languages)

- **Clone from a recording** copies a local WAV, MP3 or FLAC recording into the
  NVDA profile. Each time the voice loads, the engine uses an audible excerpt
  of up to six seconds from the recording for zero-shot cloning. If a saved
  reference becomes unusable, NVDA can read the affected utterance with its
  built-in MOSS voice.
- **Install a local voice file** also accepts a ZIP with one reference audio
  file. An optional `voice.json` can set `name` and `language`, such as
  `{"name": "Reading voice", "language": "sv"}`.
- **Refresh list** checks the public Nano, Nano Reader and demo catalogs from
  OpenMOSS. Presets in the bundled model work offline, and the manager can
  download additional reference voices individually or together. **Install from
  a web address** accepts an HTTPS link to compatible reference audio. [Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano/tree/main/assets/audio) · [Nano Reader](https://github.com/OpenMOSS/MOSS-TTS-Nano-Reader/tree/main/assets/audio) · [OpenMOSS demo](https://huggingface.co/spaces/OpenMOSS-Team/MOSS-TTS-Nano/tree/main)

The add-on and models use Apache-2.0. The archive's `licenses/` directory
includes the third-party terms and notices for the bundled runtimes.
