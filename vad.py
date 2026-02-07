"""Silero VAD helpers."""

import torch
from torch.hub import load as torch_hub_load

from config import TARGET_SAMPLE_RATE


def load_vad_model():
    """Load Silero VAD from torch.hub."""
    model, utils = torch_hub_load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]
    return model, get_speech_timestamps


def vad_has_speech(vad_model, get_speech_timestamps, chunk: torch.Tensor) -> bool:
    """Check if speech exists in a 4-second chunk."""
    speech_ts = get_speech_timestamps(
        chunk,
        vad_model,
        sampling_rate=TARGET_SAMPLE_RATE,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
    )
    return len(speech_ts) > 0
