import argparse
import time
from pathlib import Path

import npu_runtime
import ollama_runtime
import whisper_runtime


def main():
    project_dir = Path(__file__).resolve().parent
    sample_audio = project_dir / "samples" / "ko-wikiconference-2023-lecture-only.flac"
    parser = argparse.ArgumentParser(description="한국어 음성을 전사하고 요약합니다.")
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=sample_audio,
        help="전사할 음원 경로. 생략하면 공개 한국어 샘플을 사용합니다.",
    )
    parser.add_argument(
        "--pipeline",
        choices=("cpu", "igpu"),
        help="전사와 요약의 기본 장치를 함께 선택합니다. 단계별 옵션으로 바꿀 수 있습니다.",
    )
    parser.add_argument(
        "--transcription-device",
        choices=("cpu", "igpu", "npu"),
        help="cpu는 PyTorch, igpu는 DirectML(KV 캐시), npu는 FastFlowLM으로 전사합니다.",
    )
    parser.add_argument(
        "--summary-device",
        choices=("cpu", "igpu", "npu"),
        help="cpu·igpu는 Ollama EXAONE, npu는 FastFlowLM Qwen을 사용합니다.",
    )
    args = parser.parse_args()
    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        parser.error(f"음원 파일을 찾을 수 없습니다. {audio_path}")

    transcript_dir = project_dir / "transcripts"
    summary_dir = project_dir / "summaries"
    is_sample = audio_path == sample_audio.resolve()
    if not is_sample:
        transcript_dir /= "local"
        summary_dir /= "local"

    transcription_device = args.transcription_device or args.pipeline
    summary_device = args.summary_device or args.pipeline
    summary_suffix = f"_{summary_device}" if summary_device else ""
    stem = audio_path.stem
    if transcription_device == "igpu":
        stem += "_whisper-onnx-igpu-kv-cache"
    elif transcription_device == "npu":
        stem += "_whisper-large-v3-turbo-flm-npu"
    if summary_device == "npu":
        model_name = npu_runtime.QWEN_MODEL.replace(":", "-")
        source_suffix = ""
        if transcription_device != "npu":
            source_suffix = f"_from_{transcription_device or 'pytorch'}"
        summary_path = (
            summary_dir
            / f"{audio_path.stem}_summary_{model_name}_npu{source_suffix}.txt"
        )
    else:
        summary_path = summary_dir / f"{stem}_summary{summary_suffix}.txt"

    pipeline_started = time.monotonic()
    if transcription_device == "igpu":
        print("Whisper Small 전사 시작 (DirectML iGPU, KV 캐시)", flush=True)
        result, _ = whisper_runtime.transcribe_directml(audio_path)
    elif transcription_device == "npu":
        print("Whisper Large V3 Turbo 전사 시작 (NPU)", flush=True)
        result = npu_runtime.transcribe(audio_path)
    else:
        result = whisper_runtime.transcribe_pytorch(
            audio_path, device=transcription_device
        )

    saved_transcript = ""
    if not is_sample or transcription_device in ("igpu", "npu"):
        transcript_path = transcript_dir / f"{stem}.txt"
        transcript_dir.mkdir(parents=True, exist_ok=True)
        precision = 2 if transcription_device == "npu" else 1
        with transcript_path.open("w", encoding="utf-8") as f:
            for segment in result["segments"]:
                start = segment["start"]
                end = segment["end"]
                text = segment["text"].strip()
                f.write(f"[{start:.{precision}f} ~ {end:.{precision}f}] {text}\n")
        saved_transcript = f" · {transcript_path}"

    transcription_finished = time.monotonic()
    print(f"전사 완료!{saved_transcript}", flush=True)

    prompt = f"""
다음 강의 전사본을 핵심 내용 중심으로 구체적으로 요약해줘.
전문 용어는 가능한 한 원문 그대로 유지하고,
중요한 개념과 개념 간의 관계를 빠뜨리지 마.

[강의 전사본]
{result["text"]}
"""
    messages = [{"role": "user", "content": prompt}]
    if summary_device == "npu":
        print("Qwen3.5 9B 요약 시작 (NPU)", flush=True)
        summary = npu_runtime.summarize(messages)
    else:
        summary = ollama_runtime.summarize(messages, summary_device)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary, encoding="utf-8")
    pipeline_finished = time.monotonic()

    transcription_seconds = transcription_finished - pipeline_started
    summary_seconds = pipeline_finished - transcription_finished
    total_seconds = pipeline_finished - pipeline_started
    print(f"요약 완료! {summary_path}")
    print(
        f"처리 시간 | 전사 {transcription_seconds:.1f}초 | "
        f"요약 {summary_seconds:.1f}초 | 전체 {total_seconds:.1f}초"
    )


if __name__ == "__main__":
    main()
