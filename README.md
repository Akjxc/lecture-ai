# lecture-ai

한국어 강의 음성을 Whisper Small로 전사하고 EXAONE 3.5 7.8B로 요약하는 로컬 앱입니다. 본인의 노트북에서 실행 속도를 개선하는 과정에서 CPU·iGPU·NPU 구동 환경에 따른 성능 차이를 비교했습니다.
기본 샘플은 위키컨퍼런스 서울 2023의 발표 「한국어 위키백과를 위한 그로스 해킹 성장 전략」 중 11분 1초입니다. [발표 음원](samples/ko-wikiconference-2023-lecture-only.flac) · [출처와 이용 조건](samples/ATTRIBUTION.txt)

## 11분 1초 발표 샘플 성능

같은 11분 1초 발표 음원 또는 그 음원의 전사본으로 각 조건을 측정했습니다. CPU·iGPU 경로는 Whisper Small과 EXAONE 3.5 7.8B를 사용했습니다.

NPU 전사에는 FastFlowLM이 지원하는 같은 Whisper 계열의 Large V3 Turbo를 선택했습니다. NPU 요약에는 당시 이 PC에 설치돼 바로 검증할 수 있었던 XDNA 2 지원 모델 중 EXAONE 7.8B와 파라미터 규모가 가장 가까운 Qwen3.5 9B를 선택했습니다. [AMD의 Unsloth NPU 지원 안내](https://newsroom.amd.com/news/amd-unsloth-bring-npu-support-agentic-ai-applications/)

### 전사

| 장치 · 실행 경로 | 모델 | 모델 파일 크기 | KV 캐시 | 전사 시간 | 측정 구간 | 전사본 |
| --- | --- | ---: | --- | ---: | --- | --- |
| CPU · PyTorch | Whisper Small | 0.48 GB | 사용 | 98.1초 | 음성 처리부터 글자 생성까지 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-pytorch-cpu.txt) |
| Radeon 840M · DirectML | Whisper Small | 1.13 GB | 미사용 | 420.0초 | 음성 처리부터 글자 생성까지 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu.txt) |
| Radeon 840M · DirectML | Whisper Small | 1.84 GB | 사용 | 115.0초 | 음성 처리부터 글자 생성까지 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu-kv-cache.txt) |
| XDNA 2 NPU · FastFlowLM | Whisper Large V3 Turbo | 0.65 GB | 미기록 | 97.6초 | 전사 요청부터 결과 수신까지 | [보기](transcripts/ko-wikiconference-2023-lecture-only_whisper-large-v3-turbo-flm-npu.txt) |

파일 크기는 실험에 사용한 모델의 디스크 용량입니다. DirectML은 인코더와 디코더 파일을 합산했고, KV 캐시 사용 경로는 두 번째 디코더 파일도 포함합니다.

Whisper Small의 시간은 모델과 음원을 미리 불러온 뒤, 최대 30초씩 나눈 23개 구간의 처리 시간을 더한 값입니다. Turbo 전사본은 2분 13초 부근에서 영문 약어가 반복되는 오류가 있었습니다.

### 요약

세 실행에 같은 PyTorch 전사문과 프롬프트, 컨텍스트 8,192토큰을 적용했습니다. 각 조합은 새 서버에서 모델을 로드한 뒤 첫 요청으로 1회 측정했습니다. 합계는 서버 시작부터 요약 응답 완료까지입니다.

| 장치 · 실행 경로 | 모델 · 양자화 | 모델 파일 크기 | 서버 시작·모델 준비 | 요약 요청 | 합계 | 출력 토큰 | 생성 속도 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU · Ollama | EXAONE 3.5 7.8B · Q4_K_M | 4.77 GB | 8.1초 | 82.0초 | 90.1초 | 255 | 7.1토큰/초 |
| Radeon 840M · Ollama Vulkan | EXAONE 3.5 7.8B · Q4_K_M | 4.77 GB | 5.0초 | 52.1초 | 57.1초 | 254 | 8.3토큰/초 |
| XDNA 2 NPU · FastFlowLM | Qwen3.5 9B · Q4NX | 7.13 GB | 18.0초 | 38.9초 | 56.9초 | 370 | 10.9토큰/초 |

CPU와 iGPU에는 같은 Ollama EXAONE 배포본을 사용했습니다. NPU는 양자화 방식이 다른 FastFlowLM의 Qwen 배포본을 사용했고, 표에는 이 PC에 설치된 텍스트 가중치 파일 크기를 적었습니다. 생성 속도는 각 런타임이 기록한 토큰 생성 시간을 기준으로 계산했습니다. [FastFlowLM의 Qwen3.5 NPU 배포본](https://huggingface.co/FastFlowLM/Qwen3.5-9B-NPU2)

### 측정 결과에서 확인한 점

- **CPU/iGPU 전사**는 CPU(98.1초)가 iGPU(115.0초, KV 캐시 사용)보다 빨랐습니다. 같은 iGPU에서 KV 캐시를 사용하는 ONNX 모델은 캐시 없이 실행하는 ONNX 모델보다 전사 시간이 **305.0초(72.6%)** 짧았습니다(420.0초 → 115.0초). 토큰용 디코더 파일이 추가되면서 파일 합계는 1.13 GB에서 1.84 GB로 늘었음에도 불구하고, KV 캐시 적용 후 CPU와의 전사 시간 차이는 16.9초까지 줄었습니다.
- **NPU 전사**에서는 약 8억 파라미터의 Whisper Large V3 Turbo가 97.6초로, 약 2.44억 파라미터의 Whisper Small을 CPU에서 실행한 시간과 비슷했습니다. 모델과 측정 구간은 표에 표시했습니다. [Whisper 모델 규모](https://github.com/openai/whisper#available-models-and-languages)
- **CPU/iGPU 요약**은 같은 모델과 입력에서 CPU의 전체 소요 시간에 비해 iGPU의 전체 소요 시간이 **90.1초에서 57.1초로 약 37% 줄었습니다.** 출력 길이도 255토큰과 254토큰으로 비슷했습니다.
- **NPU 요약**에서는 Qwen3.5 9B가 56.9초로, 규모가 더 작은 EXAONE 7.8B의 iGPU 실행(57.1초)과 비슷했습니다. 다만 두 모델의 양자화 방식과 출력 토큰 수는 달랐습니다.

## 측정 환경

**테스트 PC** — AMD Ryzen AI 5 435 · Windows 빌드 26300 · Python 3.14.7

| 실행 장치 | 전사 | 요약 |
| --- | --- | --- |
| AMD Ryzen AI 5 435 | PyTorch 2.14.0+cpu · openai-whisper 20250625 | Ollama 0.34.0 |
| AMD Radeon 840M iGPU | ONNX Runtime DirectML 1.24.4 (FP32, opset 18) | Ollama 0.34.0 · Vulkan |
| AMD XDNA 2 NPU | FastFlowLM 1.0.13 | FastFlowLM 1.0.13 |

Radeon 드라이버는 32.0.22032.3003을 사용했습니다.

## Windows에서 실행

### 공통 준비

Python 3.14와 FFmpeg를 설치합니다. `ffmpeg`를 PATH에 추가한 뒤 프로젝트 루트에서 PowerShell을 엽니다. [Python 설치](https://www.python.org/downloads/windows/) · [FFmpeg 설치](https://ffmpeg.org/download.html)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai-whisper==20250625 ollama==0.6.2
```

### CPU

Ollama를 설치하고 실행한 뒤 EXAONE을 한 번 내려받습니다. Whisper Small 가중치는 첫 전사 때 자동으로 다운로드됩니다. [Ollama 설치](https://docs.ollama.com/windows) · [EXAONE 배포본](https://ollama.com/library/exaone3.5:7.8b)

```powershell
ollama pull exaone3.5:7.8b
.\.venv\Scripts\python.exe app.py --pipeline cpu
```

### Radeon iGPU

CPU 안내대로 EXAONE을 준비합니다. `models/whisper-small-past/`에 KV 캐시용 `encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`를 배치합니다. [Ollama 그래픽 장치 지원](https://docs.ollama.com/gpu)

```powershell
.\.venv\Scripts\python.exe -m pip install onnxruntime-directml==1.24.4
.\.venv\Scripts\python.exe app.py --pipeline igpu
```

### AMD XDNA 2 NPU

AMD NPU 드라이버를 설치하고 Unsloth Desktop에서 NPU 런타임을 준비합니다. 아래 명령으로 FastFlowLM용 Whisper Large V3 Turbo와 Qwen3.5 9B를 내려받은 뒤 실행합니다. [AMD의 Unsloth NPU 지원 안내](https://newsroom.amd.com/news/amd-unsloth-bring-npu-support-agentic-ai-applications/)

```powershell
$lemonade = Join-Path $env:USERPROFILE ".unsloth\studio\lemonade"
$flm = Join-Path $lemonade "cache\bin\flm\npu\flm.exe"
$env:FLM_MODEL_PATH = Join-Path $lemonade "flm"
& $flm pull whisper-v3:turbo
& $flm pull qwen3.5:9b
.\.venv\Scripts\python.exe app.py --transcription-device npu --summary-device npu
```

### 입력과 결과

음원 경로를 생략하면 공개 샘플을 사용합니다. 개인 음원은 다음처럼 지정하며, 결과는 `transcripts/local/`과 `summaries/local/`에 저장됩니다.

```powershell
.\.venv\Scripts\python.exe app.py ".\audio\lecture.m4a" --pipeline cpu
```

완료 후 터미널에 전사·요약·전체 시간이 표시됩니다. 앱의 전체 시간에는 전사 시작부터 요약 파일 저장까지 걸린 모델 로드, 서버 실행, 추론, 파일 저장이 포함됩니다.

공개 샘플의 CPU 실행은 요약본을 저장하고, iGPU·NPU 실행은 전사본과 요약본을 저장합니다. [CPU 요약본](summaries/ko-wikiconference-2023-lecture-only_summary_cpu.txt) · [iGPU 요약본](summaries/ko-wikiconference-2023-lecture-only_whisper-onnx-igpu-kv-cache_summary_igpu.txt) · [NPU 요약본](summaries/ko-wikiconference-2023-lecture-only_summary_qwen3.5-9b_npu.txt)

<details>
<summary>전사와 요약 장치를 따로 선택하기</summary>

`--transcription-device`와 `--summary-device`로 각각 `cpu`, `igpu`, `npu`를 지정할 수 있습니다. 예를 들어 `--transcription-device npu --summary-device igpu`는 NPU로 전사하고 Radeon에서 EXAONE으로 요약합니다.

앱이 직접 시작한 요약 서버의 컨텍스트는 Ollama에서 16,384토큰, FastFlowLM에서 8,192토큰입니다. 성능표의 요약 실험은 세 환경 모두 8,192토큰으로 맞췄습니다.

</details>
