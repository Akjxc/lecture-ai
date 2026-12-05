import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryFile

from httpx import TimeoutException
from ollama import Client, chat

SUMMARY_MODEL = "exaone3.5:7.8b"


def summarize(messages, device=None):
    if device is None:
        return chat(model=SUMMARY_MODEL, messages=messages).message.content

    ollama = shutil.which("ollama")
    if ollama is None:
        windows_install = (
            Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        )
        if not windows_install.is_file():
            raise RuntimeError(
                "Ollama 실행 파일을 찾을 수 없습니다. Ollama를 설치하거나 PATH에 추가하세요."
            )
        ollama = str(windows_install)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    use_igpu = device == "igpu"
    vulkan_enabled, vulkan_device = ("1", "0") if use_igpu else ("0", "-1")
    environment = os.environ.copy()
    environment.update(
        OLLAMA_HOST=f"127.0.0.1:{port}",
        OLLAMA_CONTEXT_LENGTH="16384",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_VULKAN=vulkan_enabled,
        OLLAMA_IGPU_ENABLE=vulkan_enabled,
        GGML_VK_VISIBLE_DEVICES=vulkan_device,
        CUDA_VISIBLE_DEVICES="-1",
        HIP_VISIBLE_DEVICES="-1",
        ROCR_VISIBLE_DEVICES="-1",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_NOPRUNE="1",
    )
    host = f"http://{environment['OLLAMA_HOST']}"
    print(f"EXAONE 요약 시작 ({device})", flush=True)

    with TemporaryFile() as server_log:
        server = subprocess.Popen(
            [ollama, "serve"],
            env=environment,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 30
            with Client(host=host, timeout=2, trust_env=False) as startup_client:
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(
                            f"Ollama 서버가 종료됐습니다. 종료 코드 {server.returncode}"
                        )
                    try:
                        installed = startup_client.list().models
                        break
                    except (ConnectionError, TimeoutException):
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                "30초 안에 Ollama 서버에 연결하지 못했습니다."
                            ) from None
                        time.sleep(0.25)

            if not any(item.model == SUMMARY_MODEL for item in installed):
                raise RuntimeError(
                    f"Ollama에서 {SUMMARY_MODEL}을 찾을 수 없습니다. 모델을 먼저 내려받으세요."
                )

            with Client(host=host, trust_env=False) as client:
                response = client.chat(
                    model=SUMMARY_MODEL, messages=messages, keep_alive="2m"
                )
                loaded = next(
                    (
                        item
                        for item in client.ps().models
                        if item.name == SUMMARY_MODEL or item.model == SUMMARY_MODEL
                    ),
                    None,
                )
            if loaded is None or loaded.size_vram is None or not loaded.size:
                raise RuntimeError(
                    "Ollama에서 EXAONE의 실제 장치 배치를 확인하지 못했습니다."
                )
            gpu_bytes = loaded.size_vram
            if use_igpu != (gpu_bytes > 0):
                raise RuntimeError(
                    f"요청한 {device} 장치와 실제 EXAONE 배치가 다릅니다. GPU 메모리 {gpu_bytes:,}바이트."
                )
            if use_igpu:
                print(
                    f"EXAONE iGPU 메모리 {gpu_bytes / 1024**3:.2f} GiB / 총 {loaded.size / 1024**3:.2f} GiB"
                )
            else:
                print("EXAONE CPU 실행 확인 (GPU 메모리 0바이트)")
            return response.message.content
        except Exception as error:
            server_log.seek(0, os.SEEK_END)
            server_log.seek(max(0, server_log.tell() - 3000))
            if log_tail := server_log.read().decode("utf-8", errors="replace").strip():
                error.add_note(f"임시 Ollama 서버 로그\n{log_tail}")
            raise
        finally:
            if server.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill.exe", "/PID", str(server.pid), "/T", "/F"],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
