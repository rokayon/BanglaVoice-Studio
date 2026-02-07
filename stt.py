"""Whisper model loading and transcription helpers."""

import asyncio
import logging

import numpy as np
import torch
from faster_whisper import WhisperModel

from config import (
    WHISPER_ALLOW_FALLBACK,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_FALLBACK_MODEL,
    WHISPER_MODEL_NAME,
)

logger = logging.getLogger("voicepipe-asr")


class WhisperTranscriber:
    """Wrap Faster-Whisper with async-friendly transcription."""

    def __init__(self):
        self.model = self._load_model()
        self._lock = asyncio.Lock()

    def _load_model(self) -> WhisperModel:
        try:
            return WhisperModel(
                WHISPER_MODEL_NAME,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "model.bin" in msg:
                if WHISPER_ALLOW_FALLBACK:
                    logger.warning(
                        "Primary model is not a ctranslate2 model. Falling back to %s",
                        WHISPER_FALLBACK_MODEL,
                    )
                    return WhisperModel(
                        WHISPER_FALLBACK_MODEL,
                        device=WHISPER_DEVICE,
                        compute_type=WHISPER_COMPUTE_TYPE,
                    )

                raise RuntimeError(
                    "The model repo is not a Faster-Whisper (ctranslate2) model. "
                    "Convert it with ctranslate2 or set WHISPER_MODEL_NAME to a "
                    "ctranslate2 Whisper model path."
                ) from exc
            raise

    async def transcribe(self, audio: torch.Tensor) -> str:
        """Transcribe audio with a single async lock."""
        async with self._lock:
            audio_np = audio.cpu().numpy().astype(np.float32)
            segments, _info = await asyncio.to_thread(
                self.model.transcribe,
                audio_np,
                language="bn",
                beam_size=1,
                vad_filter=False,
            )
            return "".join(segment.text for segment in segments).strip()
