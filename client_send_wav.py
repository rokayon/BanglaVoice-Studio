"""Simple WebSocket client to stream a WAV file and print transcriptions."""

import argparse
import asyncio
import json
import time

import librosa
import numpy as np
import websockets

WS_URL = "ws://127.0.0.1:8000/ws/asr"
TARGET_SR = 16000
FRAME_SECONDS = 0.5


def float_to_pcm16(audio: np.ndarray) -> bytes:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16).tobytes()


async def stream_wav(path: str):
    # Load and resample to 16k mono
    audio, _sr = librosa.load(path, sr=TARGET_SR, mono=True)

    async with websockets.connect(WS_URL, max_size=None) as ws:
        # Send stream config
        await ws.send(json.dumps({
            "sample_rate": TARGET_SR,
            "channels": 1,
            "sample_width": 2,
        }))

        frame_size = int(TARGET_SR * FRAME_SECONDS)
        total = len(audio)
        idx = 0

        while idx < total:
            frame = audio[idx:idx + frame_size]
            idx += frame_size
            await ws.send(float_to_pcm16(frame))
            await asyncio.sleep(FRAME_SECONDS * 0.9)

        # Read responses until server closes or timeout
        start = time.time()
        while time.time() - start < 10:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                print("TRANSCRIPT:", msg)
            except asyncio.TimeoutError:
                break


def main():
    parser = argparse.ArgumentParser(description="Stream a WAV file to the ASR server")
    parser.add_argument("wav_path", help="Path to a WAV file")
    args = parser.parse_args()

    asyncio.run(stream_wav(args.wav_path))


if __name__ == "__main__":
    main()
