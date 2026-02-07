# BanglaVoice Studio

A simple FastAPI WebSocket server for real-time Bengali speech transcription with a colorful web dashboard for mic streaming and recorded audio upload.

![Dashboard preview](Dashboard/Dashboard.png)

## Features
- Real-time mic streaming with VAD-based speech detection
- One-sentence aggregation with 1-second wait for a second chunk
- Drag-and-drop recorded audio upload for transcription
- JSON streaming responses for final transcriptions
- File logging for debugging and audit

## Requirements
- Windows (tested)
- Python 3.11
- Conda environment recommended

## Quick Setup
Run these commands exactly:

```
conda create -n <env_name> python==3.11 -y
conda activate <env_name>
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Run the Server
From this folder:

```
python app.py
```

Then open the dashboard:

```
http://127.0.0.1:8000/
```

## WebSocket Endpoint
- `ws://127.0.0.1:8000/ws/asr`

## Upload API
- `POST /api/transcribe` (multipart form field: `file`)

## Logging
- Log file: `logs/voicepipe.log`

## Notes
- The server groups up to two consecutive speech chunks into a single sentence if the second chunk arrives within 1 second.
- For live mic streaming, press **Start Mic** and **Stop Mic** to trigger a final transcription.
