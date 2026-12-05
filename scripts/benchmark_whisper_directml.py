import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_AUDIO = PROJECT_DIR / "samples" / "ko-wikiconference-2023-lecture-only.flac"


def main():
    parser = argparse.ArgumentParser(
        description="Measure Whisper Small transcription on DirectML."
    )
    parser.add_argument("--audio", type=Path, default=SAMPLE_AUDIO)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument(
        "--kv-cache", action="store_true", help="Reuse KV cache on the DirectML device."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Override the ONNX model directory for the selected mode.",
    )
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()
    if args.transcript.exists():
        parser.error(f"Transcript already exists: {args.transcript}")

    # Direct script execution puts scripts/, rather than the project root, on sys.path.
    if not __package__:
        sys.path.insert(0, str(PROJECT_DIR))

    import onnxruntime as ort

    from whisper_runtime import transcribe_directml

    with args.audio.open("rb") as source:
        audio_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    transcription, metrics = transcribe_directml(
        args.audio,
        kv_cache=args.kv_cache,
        model_dir=args.model_dir,
        device_id=args.device_id,
    )

    args.transcript.parent.mkdir(parents=True, exist_ok=True)
    with args.transcript.open("x", encoding="utf-8", newline="\n") as destination:
        for segment in transcription["segments"]:
            destination.write(
                f"[{segment['start']:.1f} ~ {segment['end']:.1f}] {segment['text']}\n"
            )
    result = {
        **metrics,
        "onnxruntime": ort.__version__,
        "audio_sha256": audio_sha256,
        "transcript": str(args.transcript),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
