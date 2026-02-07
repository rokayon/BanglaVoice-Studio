"""Audio decoding and preprocessing helpers."""

import numpy as np
import torch
import torchaudio

from config import TARGET_SAMPLE_RATE


def decode_pcm_bytes(data: bytes, channels: int, sample_width: int) -> torch.Tensor:
    """Decode raw PCM bytes to float32 mono tensor."""
    if sample_width == 2:
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample_width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return torch.from_numpy(audio)


def preprocess_audio(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Convert to 16kHz mono float32."""
    if sample_rate != TARGET_SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            audio,
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )
    return audio.float().contiguous()
