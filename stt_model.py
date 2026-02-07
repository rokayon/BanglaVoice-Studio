"""
stt_model.py
Loads the Whisper-based ASR model (fine-tuned, HuggingFace BengaliAI Whisper).
"""

import asyncio
import logging
import torch
import librosa
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

import config

logger = logging.getLogger("voicepipe-asr")


class STTModel:
    """Singleton loader for BengaliAI Whisper-based ASR model."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            try:
                logger.info("Loading BengaliAI Whisper STT model and processor...")
                cls._instance = super().__new__(cls)
                cls._instance.device = config.DEVICE
                logger.info(f"STT Model Device: {cls._instance.device.upper()}")
                cls._instance.processor = AutoProcessor.from_pretrained(
                    "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"
                )
                cls._instance.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"
                ).to(cls._instance.device)
                logger.info("STT Model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load BengaliAI Whisper STT model: {e}")
                raise
        return cls._instance

    def transcribe(self, audio_path):
        """
        Transcribe an audio file to text using BengaliAI Whisper model.
        Args:
            audio_path (str): Path to audio file.
        Returns:
            str: Transcribed text.
        """
        try:
            # Load audio and resample to 16kHz
            speech, sr = librosa.load(audio_path, sr=16000)
            # Preprocess
            inputs = self.processor(
                speech,
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            ).to(self.device)
            # Generate transcription
            with torch.no_grad():
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    generated_ids = self.model.generate(
                        inputs.input_features,
                        attention_mask=attention_mask,
                    )
                else:
                    generated_ids = self.model.generate(inputs.input_features)
            # Decode
            text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            return text
        except Exception as e:
            logger.error(f"STT transcription failed: {e}")
            return ""

    async def transcribe_tensor(self, audio_tensor):
        """
        Transcribe an in-memory audio tensor (float32, 16kHz mono) to text.
        Args:
            audio_tensor (torch.Tensor): Audio data in memory.
        Returns:
            str: Transcribed text.
        """
        try:
            return await asyncio.to_thread(self._transcribe_tensor_sync, audio_tensor)
        except Exception as e:
            logger.error(f"STT transcription failed: {e}")
            return ""

    def _transcribe_tensor_sync(self, audio_tensor):
        speech = audio_tensor.detach().cpu().numpy()
        inputs = self.processor(
            speech,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)
        with torch.no_grad():
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                generated_ids = self.model.generate(
                    inputs.input_features,
                    attention_mask=attention_mask,
                )
            else:
                generated_ids = self.model.generate(inputs.input_features)
        text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]
        return text
