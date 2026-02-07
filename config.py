"""Config values for the simple ASR server."""

import os

import torch

TARGET_SAMPLE_RATE = 16000
CHUNK_SECONDS = 4
CHUNK_SAMPLES = TARGET_SAMPLE_RATE * CHUNK_SECONDS
VAD_CHUNK_SECONDS = 1
VAD_CHUNK_SAMPLES = TARGET_SAMPLE_RATE * VAD_CHUNK_SECONDS
END_OF_SPEECH_HANGOVER_SEC = 1.0
SILENCE_CHUNKS_TO_END = 2

DEFAULT_INPUT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 1
DEFAULT_SAMPLE_WIDTH = 2  # bytes (16-bit PCM)

# Model name or local ctranslate2 path
WHISPER_MODEL_NAME = os.getenv(
    "WHISPER_MODEL_NAME",
    "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium",
)
WHISPER_ALLOW_FALLBACK = os.getenv("WHISPER_ALLOW_FALLBACK", "true").lower() == "true"
WHISPER_FALLBACK_MODEL = os.getenv(
    "WHISPER_FALLBACK_MODEL",
    "Systran/faster-whisper-medium",
)
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float32")

# Transformers Whisper settings (used in stt_model.py)
STT_MODEL_NAME = os.getenv(
    "STT_MODEL_NAME",
    "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium",
)
STT_LOCAL_DIR = os.getenv("STT_LOCAL_DIR", "")
STT_DEVICE = os.getenv("STT_DEVICE", "cpu")
STT_TORCH_DTYPE = torch.float16 if os.getenv("STT_FP16", "false").lower() == "true" else torch.float32

# Alias for compatibility with user format
DEVICE = STT_DEVICE
