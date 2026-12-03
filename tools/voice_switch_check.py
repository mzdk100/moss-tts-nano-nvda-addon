"""Verify that switching voices reuses the loaded ONNX sessions."""

import argparse
from pathlib import Path
import time

from smoke_test import _locate_module, _runtime_path


def _timed(label, fn):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    print(f"[{label}] {elapsed * 1000:.0f} ms")
    return result, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="F:/moss-tts-nano/models/MOSS-TTS-Nano-100M-ONNX")
    parser.add_argument("--codec-dir", default="F:/moss-tts-nano/models/MOSS-Audio-Tokenizer-Nano-ONNX")
    parser.add_argument("--ref-wav", default="F:/moss-tts-nano/assets/test.wav")
    parser.add_argument("--native-dir", type=Path, help="directory containing the native extension and ONNX Runtime")
    parser.add_argument("--device", default="cpu", help="cpu, directml:<adapter>, or cuda:<device>")
    args = parser.parse_args()
    directory = _locate_module(args.native_dir)
    if directory is None:
        parser.error("Build or extract the native extension and pass --native-dir.")

    import moss_tts_nano_native as native

    engine, build = _timed("load models", lambda: native.TtsEngine(
        args.model_dir, args.codec_dir, "Junhao",
        runtime_path=_runtime_path(directory, args.device), device=args.device,
    ))
    try:
        _, preset = _timed("set preset voice", lambda: engine.set_voice(name="Junhao"))
        _, clone = _timed("set cloned voice", lambda: engine.set_voice(wav_path=args.ref_wav))
        count = sum(len(chunk) for chunk in engine.speak("The cloned voice is speaking."))
        assert count > 0, "no audio after switching voice"
        assert preset < build * 0.2, "preset changed too slowly"
        assert clone < build * 0.5, "cloning took too long"
    finally:
        engine.terminate()


if __name__ == "__main__":
    main()
