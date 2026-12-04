# Lecture AI

한국어 음성을 Whisper Small로 전사하고 Ollama의 `exaone3.5:7.8b`로 요약하는 로컬 앱입니다. 기본 샘플은 현진건의 《술 권하는 사회》 낭독 27분 9초 분량입니다. [음원 출처와 이용 조건](samples/ATTRIBUTION.txt)

## Windows에서 샘플 실행

Python, FFmpeg, Ollama를 설치하고 프로젝트 폴더에서 실행합니다. Whisper Small 가중치는 처음 실행할 때 Whisper가 내려받습니다. [Whisper 설치 안내](https://github.com/openai/whisper#setup)

장시간 샘플을 재현할 때는 Ollama 서버의 컨텍스트를 16,384 토큰으로 설정합니다. Ollama 앱의 설정에서 변경하거나, 별도 PowerShell에서 `$env:OLLAMA_CONTEXT_LENGTH = '16384'`를 설정한 후 `ollama serve`를 실행합니다. [Ollama 컨텍스트 설정](https://docs.ollama.com/context-length)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai-whisper==20250625 ollama==0.6.2
ollama pull exaone3.5:7.8b
.\.venv\Scripts\python.exe app.py
```

짧은 FLEURS 샘플을 실행하려면 아래 명령을 사용합니다.

```powershell
.\.venv\Scripts\python.exe app.py samples/ko-fleurs-test.wav
```

| 샘플 | 전사본 | 요약본 |
| --- | --- | --- |
| LibriVox 27분 9초 | [전사본](transcripts/ko-librivox-sample.txt) | [요약본](summaries/ko-librivox-sample_summary.txt) |
| FLEURS 10.56초 | [전사본](transcripts/ko-fleurs-test.txt) | [요약본](summaries/ko-fleurs-test_summary.txt) |

다른 음원은 `app.py "음원경로"`로 지정합니다. 해당 결과는 `transcripts/local/`과 `summaries/local/`에 저장됩니다.

두 공개 샘플은 낭독 음성으로 전사·요약 흐름을 확인하는 데 사용합니다.

## ONNX 모델과 비교 환경

`app.py`의 전사는 PyTorch Whisper를 사용합니다. 별도의 ONNX 비교에서는 Whisper Small FP32 인코더와 KV 캐시 없는 디코더를 `onnxruntime-directml==1.24.4`의 CPU 및 DirectML 공급자로 실행했습니다. 두 ONNX 파일의 메타데이터는 PyTorch 2.14.0과 ONNX opset 18을 표시합니다.

| 항목 | 검증 환경 |
| --- | --- |
| 운영체제 | Windows 빌드 26300 |
| CPU | AMD Ryzen AI 5 435 |
| GPU 및 드라이버 | Radeon 840M, 32.0.22032.3003 |
| Python과 PyTorch | Python 3.14.7, PyTorch 2.14.0+cpu |
| 전사 | `openai-whisper==20250625`, Whisper Small |
| 요약 | Ollama 0.34.0, `exaone3.5:7.8b` (`c7c4e3d1ca22`) |

변환본을 공유할 때는 `models/whisper-small/`을 별도 GitHub Release 파일로 첨부하고, 받는 쪽에서 아래 해시를 대조할 수 있습니다. 현재 변환본의 정확한 내보내기 명령은 확인되지 않았습니다. GPU 추론 시간은 하드웨어와 드라이버에 따라 달라집니다. [GitHub Release 파일 제한](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas)

```text
39580e156e446ebbfc465ecf25c69ed8a4980ee6bbcdb524ca713db7bc4b35f2  encoder_model.onnx
fb3441ce9293c4eb71793785601b1d8120f9b968539074f60f9ff94330eb4156  decoder_model.onnx
```
