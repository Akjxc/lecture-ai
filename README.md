# Lecture AI

한국어 강의 음성을 Whisper Small로 전사하고 EXAONE 3.5 7.8B로 요약하는 로컬 앱입니다. 기본 샘플은 위키컨퍼런스 서울 2023의 발표 「한국어 위키백과를 위한 그로스 해킹 성장 전략」 중 11분 1초입니다. [발표 음원](samples/ko-wikiconference-2023-lecture-only.flac) · [출처와 이용 조건](samples/ATTRIBUTION.txt)

## Windows에서 실행

Python, FFmpeg, Ollama를 설치하고 Ollama를 시작합니다. EXAONE은 한 번 내려받아 CPU와 iGPU에서 같은 모델을 사용합니다. Whisper Small의 PyTorch 가중치는 첫 전사 때 자동으로 받습니다. [Whisper 설치 안내](https://github.com/openai/whisper#setup) · [EXAONE 배포본](https://ollama.com/library/exaone3.5:7.8b)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai-whisper==20250625 ollama==0.6.2
ollama pull exaone3.5:7.8b
```

### CPU와 Radeon iGPU 파이프라인

| 옵션 | Whisper Small 전사 | EXAONE 3.5 7.8B 요약 |
| --- | --- | --- |
| `--pipeline cpu` | PyTorch CPU | Ollama CPU |
| `--pipeline igpu` | ONNX Runtime DirectML · KV 캐시 사용 | Ollama Vulkan |

iGPU 파이프라인은 [모델 배포와 설치](#모델-배포와-설치)에 따라 KV 캐시용 ONNX 파일을 `models/whisper-small-past/`에 배치하고 `onnxruntime-directml`을 설치한 뒤 실행합니다.

```powershell
.\.venv\Scripts\python.exe app.py --pipeline cpu
.\.venv\Scripts\python.exe -m pip install onnxruntime-directml==1.24.4
.\.venv\Scripts\python.exe app.py --pipeline igpu
```

두 파이프라인은 전사 후 컨텍스트 16,384토큰으로 임시 Ollama 서버를 시작하고 EXAONE의 GPU 메모리 배치를 확인합니다. 이 PC에서 Vulkan 장치 `0`은 Radeon 840M입니다. `--transcription-device`와 `--summary-device`를 지정하면 해당 단계의 장치를 바꿀 수 있습니다. 옵션을 모두 생략하면 PyTorch로 전사하고 실행 중인 Ollama에 요약을 요청합니다. [Ollama 장치 지원](https://docs.ollama.com/gpu) · [컨텍스트 설정](https://docs.ollama.com/context-length)

공개 샘플을 PyTorch로 전사할 때는 전사문을 메모리에서 요약에 넘기고 `summaries/`에 요약본만 저장합니다. iGPU와 NPU로 전사한 샘플은 전사본도 `transcripts/`에 저장합니다. 개인 음원은 파일 경로를 인수로 넘기면 전사본과 요약본을 각각 `transcripts/local/`과 `summaries/local/`에 저장합니다.

`app.py` 실행이 끝나면 터미널의 `처리 시간` 줄에 전사·요약·전체 시간이 표시됩니다. 전체 시간은 전사 시작부터 요약 파일 저장까지이며, 해당 실행에서 발생한 모델 로드, 서버 시작·종료, 결과 저장을 포함합니다. 아래 성능표는 전사와 요약을 각각 설명된 조건에서 측정한 기록입니다.

11분 1초 샘플을 앱으로 끝까지 실행해 저장한 결과입니다. [CPU 요약본](summaries/ko-wikiconference-2023-lecture-only_summary_cpu.txt) · [iGPU 전사본](transcripts/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu-kv-cache.txt) · [iGPU 요약본](summaries/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu-kv-cache_summary_igpu.txt)

```powershell
.\.venv\Scripts\python.exe app.py ".\audio\lecture.m4a" --pipeline cpu
```

앱의 실행 순서와 결과 저장은 [app.py](app.py)에 있습니다. PyTorch와 DirectML 전사는 [whisper_runtime.py](whisper_runtime.py), EXAONE 요약은 [ollama_runtime.py](ollama_runtime.py), NPU 전사·요약은 [npu_runtime.py](npu_runtime.py)에서 처리합니다.

### 앱에서 AMD XDNA 2 NPU 사용

Windows용 Unsloth Studio에서 AMD NPU 런타임을 설치하고, 다음 PowerShell 명령으로 두 모델을 준비합니다. 앱은 Unsloth에 포함된 FastFlowLM을 로컬에서 직접 시작하고 각 단계가 끝날 때 종료합니다. 전사와 요약을 모두 NPU로 실행할 때 필요한 프로그램은 FFmpeg와 FastFlowLM입니다. Python 환경은 위 설치 명령을 따릅니다.

```powershell
$lemonade = Join-Path $env:USERPROFILE ".unsloth\studio\lemonade"
$flm = Join-Path $lemonade "cache\bin\flm\npu\flm.exe"
$env:FLM_MODEL_PATH = Join-Path $lemonade "flm"
& $flm pull whisper-v3:turbo
& $flm pull qwen3.5:9b
.\.venv\Scripts\python.exe app.py --transcription-device npu --summary-device npu
```

`--transcription-device npu`는 Whisper Large V3 Turbo로 전사하고, `--summary-device npu`는 Qwen3.5 9B로 요약합니다. 두 옵션은 독립적입니다. 예를 들어 `--transcription-device npu --summary-device igpu`는 NPU 전사본을 Radeon에서 EXAONE으로 요약합니다. 개인 음원은 같은 명령에 파일 경로를 덧붙이면 됩니다. 앱은 전사본과 요약본을 각각 저장한 경로를 출력합니다.

위 명령으로 11분 1초 샘플을 실행해 46구간의 [Whisper NPU 전사본](transcripts/ko-wikiconference-2023-lecture-only_whisper-large-v3-turbo-flm-npu.txt)과 해당 전사본으로 생성한 [Qwen NPU 요약본](summaries/ko-wikiconference-2023-lecture-only_summary_qwen3.5-9b_npu.txt)을 저장했습니다.

## 11분 1초 발표 샘플 성능

같은 발표 음원 전체 또는 그 음원의 전사본으로 각 조건을 1회 측정했습니다. **Whisper Small 전사는 PyTorch CPU가 98.1초로 가장 빨랐고, EXAONE 요약은 Vulkan iGPU가 102.6초로 가장 빨랐습니다.**

### Whisper Small 전사

| 실행 경로 | 장치 | KV 캐시 | 전사 시간 | PyTorch와 문장이 일치한 구간 | 전사본 |
| --- | --- | --- | ---: | ---: | --- |
| PyTorch | CPU | 사용 | 98.1초 | 기준 23구간 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-pytorch-cpu.txt) |
| ONNX Runtime DirectML | Radeon 840M | 미사용 | 420.0초 | 20/23 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu.txt) |
| ONNX Runtime DirectML | Radeon 840M | 사용 | 115.0초 | 23/23 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu-kv-cache.txt) |

Radeon 840M에서 KV 캐시를 사용하면 전사 시간이 **305.0초(72.6%)** 줄었습니다. 캐시 없는 전사본은 공백·문장부호·대소문자를 정규화하면 PyTorch 전사문 1,790자와 한 글자 삭제, 한 글자 치환만큼 차이가 났습니다. 두 조건은 [DirectML 비교 실행](#directml-비교-실행)의 명령으로 재현할 수 있습니다.

661초 음원을 최대 30초씩 23구간으로 나누고 구간마다 문맥을 초기화했습니다. 한국어, FP32, `temperature=0`, CPU 스레드 6개를 사용했습니다. 시간은 멜 스펙트로그램 계산부터 인코더·디코더 실행까지의 합계이며, 음원 읽기·모델 로드·파일 저장은 제외했습니다. DirectML 프로파일에서 GPU와 일부 CPU 연산을 확인했습니다. 캐시 사용 시 K/V 텐서는 구간 안에서 iGPU 메모리에 유지됩니다.

### Whisper Large V3 Turbo 전사 · AMD XDNA 2 NPU

Ryzen AI 5 435에서 Unsloth에 포함된 FastFlowLM 1.0.13의 NPU용 실행 파일로 `whisper-v3:turbo`를 실행했습니다. 661초짜리 샘플 전체를 16 kHz 모노 PCM WAV로 변환하고 한국어(`ko`)로 전사를 요청했습니다. 서버 로그에는 `NPU Locked!`와 입력 길이 661초가 기록됐습니다. [FastFlowLM의 Whisper NPU 구현과 측정 조건](https://fastflowlm.com/docs/benchmarks/whisper_results/)

**전사 요청부터 응답까지 97.6초**가 걸렸습니다(음원 길이의 14.8%). WAV 변환과 서버 시작은 제외했습니다. 응답에는 한국어 전사 46구간과 마지막 타임스탬프 661.00초가 들어 있습니다. Whisper Small 벤치마크와는 모델·구간 분할·측정 범위가 다릅니다. 첫 구간의 ‘유저수 위치’(Small CPU)는 ‘유저수 유치’(Turbo NPU)로 전사됐고, NPU 전사본의 133.50~163.50초에는 영문 약어를 길게 반복하는 오류가 있습니다. [NPU 전사본](transcripts/ko-wikiconference-2023-lecture-only_whisper-large-v3-turbo-flm-npu.txt)

### EXAONE 3.5 7.8B 요약

| 실행 경로 | 요약 총시간 | 모델 로드 | 출력 토큰 | 생성 속도 |
| --- | ---: | ---: | ---: | ---: |
| Ollama CPU | 146.0초 | 12.8초 | 560 | 7.0토큰/초 |
| Ollama Vulkan · Radeon 840M | 102.6초 | 9.2초 | 486 | 8.0토큰/초 |

두 장치에 앱의 기본 PyTorch 전사로 만든 같은 입력 1,618토큰을 전달했습니다. 컨텍스트는 16,384토큰, 측정 시 `temperature=0`이었습니다. 요약 총시간은 전사가 끝난 뒤 서버 시작부터 모델 로드, 요약 생성, 서버 종료까지입니다.

iGPU의 총시간은 **43.4초(약 30%)** 짧았고 출력 길이도 달랐습니다. 표의 생성 속도는 출력 토큰 수를 Ollama가 보고한 생성 시간으로 나눈 값입니다. 모델 배치 API가 보고한 GPU 메모리는 CPU 실행에서 0바이트, iGPU 실행에서 6.45 GiB였습니다. [Ollama 모델 배치 API](https://docs.ollama.com/api/ps)

### Qwen3.5 9B 요약 · AMD XDNA 2 NPU

Ryzen AI 5 435에서 Unsloth Studio와 FastFlowLM으로 같은 강의의 PyTorch 전사본과 타임스탬프를 입력해 요약 시간을 측정했습니다. Unsloth 로그에서 요청이 Lemonade의 `qwen3.5-9b-FLM`으로 전달되고 NPU용 `flm.exe`가 컨텍스트 8,192토큰으로 실행된 것을 확인했습니다. NPU 드라이버는 `32.0.203.314`였습니다. [AMD의 Unsloth NPU 지원 안내](https://newsroom.amd.com/news/amd-unsloth-bring-npu-support-agentic-ai-applications/)

| 모델 | CLI 실행부터 응답 완료까지 | 모델 로드 요청 | 채팅 요청 |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B-NPU2 | 137.6초 | 39.6초 | 95.0초 |

이미 다운로드된 모델을 Studio 서버가 실행 중인 상태에서 처음 로드해 1회 측정했습니다. CLI 시간에는 모델 로드와 채팅 요청이 포함됩니다. EXAONE 측정과는 모델, 런타임, 입력 형식, 서버 시작·종료 포함 여부가 달라 장치 간 속도 차이를 이 수치만으로 계산하기 어렵습니다.

## DirectML 비교 실행

아래 모델 배포 절차에 맞춰 ONNX 파일을 배치한 뒤 실행합니다. 두 명령 모두 위의 661초 샘플을 사용하고, 완료 시 측정 시간과 전사본 경로를 출력합니다. 재실행할 때는 `--transcript`에 새 파일명을 지정합니다. 다른 음원은 `--audio`, 다른 DirectML 장치는 `--device-id`로 선택할 수 있습니다. [비교 스크립트](scripts/benchmark_whisper_directml.py)

```powershell
.\.venv\Scripts\python.exe -m pip install onnxruntime-directml==1.24.4
.\.venv\Scripts\python.exe scripts/benchmark_whisper_directml.py --transcript transcripts/local/whisper-directml-no-cache.txt
.\.venv\Scripts\python.exe scripts/benchmark_whisper_directml.py --kv-cache --transcript transcripts/local/whisper-directml-kv-cache.txt
```

## 모델 배포와 설치

CPU 파이프라인은 Whisper의 자동 다운로드와 `ollama pull`로 모델을 준비할 수 있습니다. iGPU 파이프라인과 DirectML 벤치마크에 쓰는 ONNX 가중치는 Git에서 제외하며 GitHub Release의 첨부 파일로 별도 배포할 수 있습니다. **2026-12-05 기준 이 저장소의 공개 릴리스는 0개입니다.** [프로젝트 Releases](https://github.com/Akjxc/lecture-ai/releases)

**배포자**는 프로젝트 루트에서 실행에 필요한 파일만 두 ZIP으로 묶습니다. 캐시 사용 경로는 첫 호출용 디코더와 이후 토큰용 디코더를 각각 로드합니다. GitHub에서 해당 코드 버전의 릴리스를 만들고 두 ZIP과 Whisper 라이선스 사본을 첨부합니다. [GitHub Releases 안내](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) · [Whisper 라이선스](https://github.com/openai/whisper/blob/main/LICENSE)

```powershell
Compress-Archive -Path models/whisper-small/encoder_model.onnx, models/whisper-small/decoder_model.onnx -DestinationPath whisper-small.zip
Compress-Archive -Path models/whisper-small-past/encoder_model.onnx, models/whisper-small-past/decoder_model.onnx, models/whisper-small-past/decoder_with_past_model.onnx -DestinationPath whisper-small-past.zip
```

**사용자**는 배포된 ZIP을 프로젝트 루트에 내려받고 비교할 모드의 압축을 풉니다. 다음 명령으로 설치된 파일의 SHA-256을 확인할 수 있습니다.

```powershell
Expand-Archive whisper-small.zip -DestinationPath models/whisper-small
Expand-Archive whisper-small-past.zip -DestinationPath models/whisper-small-past
Get-FileHash models/whisper-small/*.onnx, models/whisper-small-past/*.onnx -Algorithm SHA256 | Format-List Path, Hash
```

| 모드 | 실행에 필요한 파일 | 측정에 사용한 SHA-256 |
| --- | --- | --- |
| 두 모드 공통 | 각 폴더의 `encoder_model.onnx` | `39580e156e446ebbfc465ecf25c69ed8a4980ee6bbcdb524ca713db7bc4b35f2` |
| 캐시 없음 | `decoder_model.onnx` | `fb3441ce9293c4eb71793785601b1d8120f9b968539074f60f9ff94330eb4156` |
| 캐시 사용 | `decoder_model.onnx` | `e697585615c322dd2fcd4b196443fb744d1ac85ddda3a6d266facdfbb32df502` |
| 캐시 사용 | `decoder_with_past_model.onnx` | `53251e6f7815399f172aad18a52a7351b6b8324e3dc7da287af34ed9e6779bbd` |

### 직접 ONNX로 내보내기

릴리스 파일을 받기 전에 시험하려면 별도 Python 환경에서 `python -m pip install "optimum[onnxruntime]==2.1.0" optimum-onnx==0.1.0 transformers==4.57.6`로 내보내기 도구를 준비합니다. 아래 명령은 새 디렉터리에 모델을 생성합니다. 비교 스크립트 실행 시 기본 모드에는 `--model-dir models/export-no-cache`, `--kv-cache` 모드에는 `--model-dir models/export-kv-cache`를 함께 지정합니다. 캐시 없는 측정본의 최초 내보내기 명령은 확인되지 않아, 동일 파일 여부는 위 해시로 확인합니다. [Optimum 내보내기 문서](https://huggingface.co/docs/optimum-onnx/en/onnx/usage_guides/export_a_model)

```powershell
optimum-cli export onnx --model openai/whisper-small --task automatic-speech-recognition models/export-no-cache
optimum-cli export onnx --model openai/whisper-small --task automatic-speech-recognition-with-past models/export-kv-cache
```

앱의 iGPU 파이프라인에서 직접 내보낸 모델을 사용하려면 캐시 사용 모델의 세 ONNX 파일을 `models/whisper-small-past/`에 배치합니다.

캐시 사용 측정본은 Optimum 2.1.0, optimum-onnx 0.1.0, Transformers 4.57.6으로 내보냈습니다. Python 3.14 환경에서는 임시 내보내기 도구의 `WhisperOnnxConfig.NORMALIZED_CONFIG_CLASS`를 `staticmethod`로 감쌌습니다. 내보내기는 종료 코드 0으로 끝났고 기본 허용 오차 `atol=1e-5`를 초과하는 수치 검증 경고가 있었습니다.

## 측정 환경

| 항목 | 버전 또는 사양 |
| --- | --- |
| 시스템 | Windows 빌드 26300 · AMD Ryzen AI 5 435 |
| 그래픽 | Radeon 840M · 드라이버 32.0.22032.3003 · 장치 0 |
| 전사 | Python 3.14.7 · PyTorch 2.14.0+cpu · openai-whisper 20250625 |
| ONNX | onnxruntime-directml 1.24.4 · Whisper Small FP32 · opset 18 |
| 요약 | Ollama 0.34.0 · `exaone3.5:7.8b` · 모델 ID `c7c4e3d1ca22` |
