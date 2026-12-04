import argparse
from pathlib import Path
import time

import whisper
from ollama import chat

project_dir = Path(__file__).resolve().parent
sample_dir = project_dir / "samples"
sample_audio = sample_dir / "ko-librivox-sample.mp3"
public_samples = {sample_audio, sample_dir / "ko-fleurs-test.wav"}
parser = argparse.ArgumentParser(description="한국어 음성을 전사하고 요약합니다.")
parser.add_argument(
    "audio",
    nargs="?",
    type=Path,
    default=sample_audio,
    help="전사할 음원 경로. 생략하면 공개 한국어 샘플을 사용합니다.",
)
audio_path = parser.parse_args().audio.resolve()
if not audio_path.is_file():
    parser.error(f"음원 파일을 찾을 수 없습니다. {audio_path}")

transcript_dir = project_dir / "transcripts"
summary_dir = project_dir / "summaries"
if audio_path not in public_samples:
    transcript_dir /= "local"
    summary_dir /= "local"

transcript_path = transcript_dir / f"{audio_path.stem}.txt"
summary_path = summary_dir / f"{audio_path.stem}_summary.txt"

model = whisper.load_model("small")

start_time = time.time()

result = model.transcribe(str(audio_path), language="ko", verbose=None)

transcript_path.parent.mkdir(parents=True, exist_ok=True)
with transcript_path.open("w", encoding="utf-8") as f:
    for segment in result["segments"]:
        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()

        f.write(f"[{start:.1f} ~ {end:.1f}] {text}\n")

elapsed = time.time() - start_time

print(f"전사 완료! 경과 시간: {elapsed:.1f}초")

prompt = f"""
다음 강의 전사본을 핵심 내용 중심으로 구체적으로 요약해줘.
전문 용어는 가능한 한 원문 그대로 유지하고,
중요한 개념과 개념 간의 관계를 빠뜨리지 마.

[강의 전사본]
{result["text"]}
"""

response = chat(
    model = "exaone3.5:7.8b",
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]
)

summary_path.parent.mkdir(parents=True, exist_ok=True)
with summary_path.open("w", encoding="utf-8") as f:
    f.write(response.message.content)

print("요약 완료!")
