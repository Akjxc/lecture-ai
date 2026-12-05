from pathlib import Path
from time import perf_counter

import torch
import whisper
from whisper.decoding import DecodingTask, Inference

MODEL_ROOT = Path(__file__).resolve().parent / "models"
DIRECTML = "DmlExecutionProvider"
CPU_THREADS = 6


class OnnxDecoder(Inference):
    def __init__(self, decoder):
        self.decoder = decoder
        self.audio_features = None

    def logits(self, tokens, audio_features):
        if self.audio_features is None:
            self.audio_features = audio_features.numpy()
        (logits,) = self.decoder.run(
            ["logits"],
            {"input_ids": tokens.numpy(), "encoder_hidden_states": self.audio_features},
        )
        return torch.from_numpy(logits)

    def cleanup_caching(self):
        self.audio_features = None


class CachedOnnxDecoder(Inference):
    def __init__(self, decoder, decoder_with_past, device_id):
        self.decoder = decoder
        self.decoder_with_past = decoder_with_past
        self.device_id = device_id
        self.past = {}

    def logits(self, tokens, audio_features):
        if self.past:
            session = self.decoder_with_past
            binding = session.io_binding()
            binding.bind_cpu_input("input_ids", tokens[:, -1:].contiguous().numpy())
            for name, value in self.past.items():
                binding.bind_ortvalue_input(name, value)
        else:
            session = self.decoder
            binding = session.io_binding()
            binding.bind_cpu_input("input_ids", tokens.numpy())
            binding.bind_cpu_input("encoder_hidden_states", audio_features.numpy())

        output_names = [output.name for output in session.get_outputs()]
        for name in output_names:
            if name == "logits":
                binding.bind_output(name, "cpu")
            else:
                binding.bind_output(name, "dml", self.device_id)
        session.run_with_iobinding(binding)
        outputs = dict(zip(output_names, binding.get_outputs(), strict=True))

        # The first call creates self- and cross-attention cache tensors.
        # Later calls update self-attention while retaining the original cross-attention tensors.
        for name, value in outputs.items():
            if name.startswith("present."):
                self.past[name.replace("present.", "past_key_values.", 1)] = value
        return torch.from_numpy(outputs["logits"].numpy())

    def cleanup_caching(self):
        self.past.clear()


def directml_session(path, device_id):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=[(DIRECTML, {"device_id": str(device_id)}), "CPUExecutionProvider"],
    )
    session.disable_fallback()
    if session.get_providers()[0] != DIRECTML:
        raise RuntimeError(
            f"{path.name} selected {session.get_providers()}, expected {DIRECTML}"
        )
    return session


def validate_decoder_cache(decoder, decoder_with_past):
    required = {
        item.name
        for item in decoder_with_past.get_inputs()
        if item.name.startswith("past_key_values.")
    }
    initial = {
        item.name.replace("present.", "past_key_values.", 1)
        for item in decoder.get_outputs()
        if item.name.startswith("present.")
    }
    updated = {
        item.name.replace("present.", "past_key_values.", 1)
        for item in decoder_with_past.get_outputs()
        if item.name.startswith("present.")
    }
    self_attention = {name for name in required if ".decoder." in name}
    if (
        not self_attention
        or initial != required
        or not self_attention <= updated <= required
    ):
        raise ValueError(
            "The selected ONNX decoders do not have compatible KV cache inputs and outputs."
        )


def transcribe_pytorch(audio_path, device=None):
    model = whisper.load_model("small", device=device)
    return model.transcribe(str(audio_path), language="ko", verbose=None)


def transcribe_directml(audio_path, *, kv_cache=True, model_dir=None, device_id=0):
    if model_dir is None:
        folder = "whisper-small-past" if kv_cache else "whisper-small"
        model_dir = MODEL_ROOT / folder

    required = ["encoder_model.onnx", "decoder_model.onnx"]
    if kv_cache:
        required.append("decoder_with_past_model.onnx")
    for filename in required:
        path = model_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Whisper ONNX 모델 파일을 찾을 수 없습니다. {path}"
            )

    torch.set_num_threads(CPU_THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    audio = whisper.load_audio(str(audio_path))
    backend = "onnx-igpu-kv-cache" if kv_cache else "onnx-igpu"
    model = whisper.load_model("small", device="cpu")
    encoder = directml_session(model_dir / "encoder_model.onnx", device_id)
    decoder = directml_session(model_dir / "decoder_model.onnx", device_id)
    decoder_with_past = None
    if kv_cache:
        decoder_with_past = directml_session(
            model_dir / "decoder_with_past_model.onnx", device_id
        )
        validate_decoder_cache(decoder, decoder_with_past)

    options = whisper.DecodingOptions(
        language="ko",
        task="transcribe",
        temperature=0,
        fp16=False,
        without_timestamps=True,
    )
    window_size = whisper.audio.N_SAMPLES
    sample_rate = whisper.audio.SAMPLE_RATE
    offsets = range(0, len(audio), window_size)
    segments = []
    total_tokens = 0
    total_seconds = 0.0
    print(
        f"{backend}: {len(audio) / sample_rate:.1f}s, {len(offsets)} windows",
        flush=True,
    )

    for index, start in enumerate(offsets, start=1):
        end = min(start + window_size, len(audio))
        with torch.inference_mode():
            start_time = perf_counter()
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(audio[start:end])
            ).unsqueeze(0)
            task = DecodingTask(model, options)
            if decoder_with_past is None:
                task.inference = OnnxDecoder(decoder)
            else:
                task.inference = CachedOnnxDecoder(
                    decoder, decoder_with_past, device_id
                )
            (features,) = encoder.run(
                ["last_hidden_state"], {"input_features": mel.numpy()}
            )
            (transcription,) = task.run(torch.from_numpy(features))
            window_seconds = perf_counter() - start_time

        total_seconds += window_seconds
        total_tokens += len(transcription.tokens)
        segments.append(
            {
                "start": start / sample_rate,
                "end": end / sample_rate,
                "text": transcription.text,
            }
        )
        print(
            f"{index}/{len(offsets)} windows, last {window_seconds:.1f}s, total {total_seconds:.1f}s",
            flush=True,
        )

    result = {
        "text": " ".join(segment["text"] for segment in segments),
        "segments": segments,
    }
    metrics = {
        "backend": backend,
        "device_id": device_id,
        "audio_seconds": len(audio) / sample_rate,
        "windows": len(offsets),
        "threads": CPU_THREADS,
        "inference_seconds": total_seconds,
        "tokens": total_tokens,
    }
    return result, metrics
