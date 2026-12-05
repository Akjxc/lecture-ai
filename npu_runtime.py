import os
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import httpx

WHISPER_MODEL = "whisper-v3:turbo"
QWEN_MODEL = "qwen3.5:9b"


@contextmanager
def flm_server(*model_args):
    """Run the NPU build shipped with Unsloth on a private loopback port."""
    lemonade = Path.home() / ".unsloth" / "studio" / "lemonade"
    executable = lemonade / "cache/bin/flm/npu/flm.exe"
    if not executable.is_file():
        raise RuntimeError(
            f"Unsloth Studio에서 AMD NPU 런타임을 먼저 설치하세요. 필요한 파일: {executable}"
        )
    env = os.environ.copy()
    env.setdefault("FLM_MODEL_PATH", str(lemonade / "flm"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    command = [
        str(executable),
        "serve",
        *model_args,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with (
        TemporaryFile() as log,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,
            timeout=httpx.Timeout(None, connect=5),
        ) as client,
    ):
        server = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 180
            while server.poll() is None:
                try:
                    if client.get("/v1/models", timeout=2).is_success:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "FastFlowLM NPU 서버 시작 시간이 초과됐습니다. 모델 다운로드 상태를 확인하세요."
                    )
                time.sleep(0.5)
            else:
                raise RuntimeError(
                    f"FastFlowLM NPU 서버가 종료됐습니다. 종료 코드 {server.returncode}"
                )
            yield client
        except Exception as error:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
            error.add_note(log.read().decode("utf-8", errors="replace"))
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def transcribe(audio_path):
    with TemporaryDirectory() as directory:
        wav = Path(directory) / "audio.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav),
            ],
            check=True,
        )
        with flm_server("--asr", WHISPER_MODEL) as client, wav.open("rb") as audio:
            response = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("audio.wav", audio, "audio/wav")},
                data={
                    "model": WHISPER_MODEL,
                    "language": "ko",
                    "response_format": "verbose_json",
                },
            )
            response.raise_for_status()
            return response.json()


def summarize(messages):
    with flm_server(QWEN_MODEL, "--ctx-len", "8192") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": QWEN_MODEL,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 1536,
                "think": False,
            },
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        if not text or not text.strip():
            raise RuntimeError("FastFlowLM에서 빈 요약을 반환했습니다.")
        return text.strip()
