"""FastAPI WebSocket server for real-time Bengali ASR."""

import asyncio
import json
from pathlib import Path
from dataclasses import dataclass, field

import io

import librosa
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from audio import decode_pcm_bytes, preprocess_audio
from config import (
    DEFAULT_CHANNELS,
    DEFAULT_INPUT_SAMPLE_RATE,
    DEFAULT_SAMPLE_WIDTH,
    VAD_CHUNK_SAMPLES,
    END_OF_SPEECH_HANGOVER_SEC,
)
from logging_setup import setup_logging
from stt_model import STTModel
from vad import load_vad_model, vad_has_speech

logger = setup_logging()


@dataclass
class StreamState:
    """Per-connection state and buffers."""

    sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE
    channels: int = DEFAULT_CHANNELS
    sample_width: int = DEFAULT_SAMPLE_WIDTH
    stream_buffer: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float32))
    speech_buffer: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float32))
    speech_active: bool = False
    pending_end_at: float | None = None
    pending_chunks: list[torch.Tensor] = field(default_factory=list)


def create_app() -> FastAPI:
    """Create and configure the FastAPI app."""
    app = FastAPI()

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def root():
        """Dashboard UI."""
        index_path = static_dir / "index.html"
        return index_path.read_text(encoding="utf-8")

    @app.get("/ui")
    async def ui_redirect():
        """Redirect legacy UI path to root dashboard."""
        return RedirectResponse(url="/")

    @app.post("/api/transcribe")
    async def transcribe_file(file: UploadFile):
        """Transcribe an uploaded audio file."""
        data = await file.read()
        if not data:
            return {"text": ""}

        audio, _sr = librosa.load(io.BytesIO(data), sr=16000, mono=True)
        audio_tensor = torch.from_numpy(audio.astype("float32"))
        # Upload VAD chunk logging (1s chunks)
        total_samples = audio_tensor.numel()
        num_chunks = 0
        speech_chunks = 0
        for start in range(0, total_samples, VAD_CHUNK_SAMPLES):
            chunk = audio_tensor[start:start + VAD_CHUNK_SAMPLES]
            if chunk.numel() == 0:
                continue
            num_chunks += 1
            if vad_has_speech(vad_model, get_speech_timestamps, chunk):
                speech_chunks += 1
                start_sec = start / 16000.0
                end_sec = min(start + VAD_CHUNK_SAMPLES, total_samples) / 16000.0
                logger.info(
                    "Upload speech chunk %s: %.2fs-%.2fs",
                    speech_chunks,
                    start_sec,
                    end_sec,
                )
                chunk_text = await transcriber.transcribe_tensor(chunk)
                if chunk_text:
                    logger.info(
                        "Upload chunk %s text: %s",
                        speech_chunks,
                        chunk_text,
                    )

        logger.info(
            "Upload VAD chunks: total=%s, speech=%s",
            num_chunks,
            speech_chunks,
        )

        text = await transcriber.transcribe_tensor(audio_tensor)
        logger.info("Transcription (upload): %s", text)
        return {"text": text}

    # Load models once for the server
    vad_model, get_speech_timestamps = load_vad_model()
    transcriber = STTModel()

    @app.websocket("/ws/asr")
    async def websocket_asr(ws: WebSocket):
        """WebSocket handling: receive audio frames and send transcripts."""
        await ws.accept()
        state = StreamState()
        logger.info("Client connected")

        async def send_final(text: str):
            if not text:
                return
            logger.info("Transcription: %s", text)
            if ws.client_state == WebSocketState.CONNECTED:
                try:
                    await ws.send_text(json.dumps({"type": "final", "text": text}))
                except RuntimeError:
                    pass

        try:
            while True:
                try:
                    message = await ws.receive()
                except WebSocketDisconnect:
                    break
                except RuntimeError:
                    break

                if message.get("type") == "websocket.disconnect":
                    break

                if "text" in message and message["text"]:
                    # Stream config block
                    try:
                        payload = json.loads(message["text"])
                        if payload.get("event") == "end":
                            if state.speech_active and state.speech_buffer.numel() > 0:
                                state.pending_chunks.append(state.speech_buffer)
                            state.speech_buffer = torch.empty(0, dtype=torch.float32)
                            state.speech_active = False

                            if state.pending_chunks:
                                combined = torch.cat(state.pending_chunks[:2])
                                text = await transcriber.transcribe_tensor(combined)
                                await send_final(text)

                            state.pending_chunks = []
                            state.pending_end_at = None
                            continue
                        state.sample_rate = int(payload.get("sample_rate", state.sample_rate))
                        state.channels = int(payload.get("channels", state.channels))
                        state.sample_width = int(payload.get("sample_width", state.sample_width))
                        logger.info(
                            "Updated stream config: sr=%s, ch=%s, width=%s",
                            state.sample_rate,
                            state.channels,
                            state.sample_width,
                        )
                    except json.JSONDecodeError:
                        logger.warning("Ignoring non-JSON text message")
                    continue

                if "bytes" in message and message["bytes"]:
                    # Preprocessing block
                    audio = decode_pcm_bytes(
                        message["bytes"],
                        state.channels,
                        state.sample_width,
                    )
                    audio = preprocess_audio(audio, state.sample_rate)

                    # Buffering block
                    state.stream_buffer = (
                        torch.cat([state.stream_buffer, audio])
                        if state.stream_buffer.numel() > 0
                        else audio
                    )

                    # Chunking + VAD block
                    while state.stream_buffer.numel() >= VAD_CHUNK_SAMPLES:
                        chunk = state.stream_buffer[:VAD_CHUNK_SAMPLES]
                        state.stream_buffer = state.stream_buffer[VAD_CHUNK_SAMPLES:]

                        now = asyncio.get_running_loop().time()
                        if state.pending_end_at is not None and not state.speech_active:
                            if now >= state.pending_end_at and state.pending_chunks:
                                combined = torch.cat(state.pending_chunks[:1])
                                text = await transcriber.transcribe_tensor(combined)
                                await send_final(text)
                                state.pending_chunks = []
                                state.pending_end_at = None

                        if vad_has_speech(vad_model, get_speech_timestamps, chunk):
                            if not state.speech_active:
                                state.speech_active = True
                                state.pending_end_at = None
                                logger.info("Speech started")
                                state.speech_buffer = torch.empty(0, dtype=torch.float32)

                            # Speech buffer block
                            state.speech_buffer = (
                                torch.cat([state.speech_buffer, chunk])
                                if state.speech_buffer.numel() > 0
                                else chunk
                            )
                        elif state.speech_active:
                            # End-of-speech block
                            logger.info("Speech ended")
                            if state.speech_buffer.numel() > 0:
                                state.pending_chunks.append(state.speech_buffer)

                            state.speech_buffer = torch.empty(0, dtype=torch.float32)
                            state.speech_active = False

                            if len(state.pending_chunks) >= 2:
                                combined = torch.cat(state.pending_chunks[:2])
                                text = await transcriber.transcribe_tensor(combined)
                                await send_final(text)
                                state.pending_chunks = []
                                state.pending_end_at = None
                            else:
                                state.pending_end_at = now + END_OF_SPEECH_HANGOVER_SEC

        except WebSocketDisconnect:
            logger.info("Client disconnected")
        except Exception as exc:
            logger.exception("WebSocket error: %s", exc)
        finally:
            # Final flush on disconnect (log only if socket already closed)
            if state.speech_buffer.numel() > 0:
                try:
                    state.pending_chunks.append(state.speech_buffer)
                    combined = torch.cat(state.pending_chunks[:2])
                    text = await transcriber.transcribe_tensor(combined)
                    await send_final(text)
                except Exception:
                    logger.exception("Failed to transcribe final buffer")

    return app
