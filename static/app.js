const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript");
const liveEl = document.getElementById("live");
const wsUrlInput = document.getElementById("wsUrl");
const eventsEl = document.getElementById("events");
const levelEl = document.getElementById("level");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");

let selectedFile = null;

let audioContext;
let processor;
let mediaStream;
let socket;
let stopping = false;
let closeTimer;

function setStatus(text) {
  statusEl.textContent = text;
  statusEl.classList.remove("live", "error");
  if (text === "Streaming" || text === "Connected") {
    statusEl.classList.add("live");
  }
  if (text === "Error") {
    statusEl.classList.add("error");
  }
}

function logEvent(text) {
  const time = new Date().toLocaleTimeString();
  eventsEl.textContent = `[${time}] ${text}\n` + eventsEl.textContent;
}

function setUploadFile(file) {
  selectedFile = file;
  uploadBtn.disabled = !file;
  if (file) {
    logEvent(`Selected file: ${file.name}`);
  }
}

function floatTo16BitPCM(float32Array) {
  const output = new Int16Array(float32Array.length);
  for (let i = 0; i < float32Array.length; i += 1) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    output[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return output.buffer;
}

function downsampleBuffer(buffer, inputSampleRate, outputSampleRate) {
  if (outputSampleRate === inputSampleRate) {
    return buffer;
  }
  const sampleRateRatio = inputSampleRate / outputSampleRate;
  const newLength = Math.round(buffer.length / sampleRateRatio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * sampleRateRatio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i += 1) {
      accum += buffer[i];
      count += 1;
    }
    result[offsetResult] = accum / count;
    offsetResult += 1;
    offsetBuffer = nextOffsetBuffer;
  }

  return result;
}

async function startMic() {
  const wsUrl = wsUrlInput.value.trim();
  if (!wsUrl) return;

  socket = new WebSocket(wsUrl);
  socket.binaryType = "arraybuffer";

  socket.onopen = () => {
    setStatus("Connected");
    logEvent("WebSocket connected");
    socket.send(JSON.stringify({
      sample_rate: 16000,
      channels: 1,
      sample_width: 2,
    }));
  };

  socket.onmessage = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch (_err) {
      payload = { type: "final", text: event.data };
    }

    if (payload.type === "partial") {
      liveEl.textContent = payload.text || "";
      return;
    }

    if (payload.type === "final") {
      if (payload.text) {
        transcriptEl.textContent += (transcriptEl.textContent ? "\n" : "") + payload.text;
        liveEl.textContent = "";
        logEvent("Transcription received");
      }
      if (stopping) {
        stopping = false;
        if (closeTimer) {
          clearTimeout(closeTimer);
          closeTimer = null;
        }
        socket.close();
      }
    }
  };

  socket.onclose = () => {
    setStatus("Disconnected");
    logEvent("WebSocket closed");
  };

  socket.onerror = () => {
    setStatus("Error");
    logEvent("WebSocket error");
  };

  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  audioContext = new (window.AudioContext || window.webkitAudioContext)();
  const inputSampleRate = audioContext.sampleRate;

  const source = audioContext.createMediaStreamSource(mediaStream);
  processor = audioContext.createScriptProcessor(4096, 1, 1);

  processor.onaudioprocess = (event) => {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    const input = event.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < input.length; i += 1) {
      sum += input[i] * input[i];
    }
    const rms = Math.sqrt(sum / input.length);
    const level = Math.min(1, rms * 3);
    levelEl.style.width = `${Math.round(level * 100)}%`;
    const downsampled = downsampleBuffer(input, inputSampleRate, 16000);
    const pcm = floatTo16BitPCM(downsampled);
    socket.send(pcm);
  };

  source.connect(processor);
  processor.connect(audioContext.destination);

  startBtn.disabled = true;
  stopBtn.disabled = false;
  setStatus("Streaming");
  logEvent("Microphone streaming started");
}

function stopMic() {
  if (processor) {
    processor.disconnect();
    processor = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ event: "end" }));
    logEvent("Sent end event");
    stopping = true;
    setStatus("Processing");
    logEvent("Waiting for transcription");
    closeTimer = setTimeout(() => {
      if (socket) {
        socket.close();
        socket = null;
      }
    }, 60000);
  }
  levelEl.style.width = "0%";
  startBtn.disabled = false;
  stopBtn.disabled = true;
  logEvent("Microphone stopped");
}

startBtn.addEventListener("click", startMic);
stopBtn.addEventListener("click", stopMic);

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragging");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragging");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragging");
  const file = e.dataTransfer.files?.[0];
  if (file) {
    setUploadFile(file);
  }
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) {
    setUploadFile(file);
  }
});

uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  uploadBtn.disabled = true;
  logEvent("Uploading file for transcription");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/api/transcribe", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (data.text) {
      transcriptEl.textContent += (transcriptEl.textContent ? "\n" : "") + data.text;
      logEvent("Upload transcription received");
    } else {
      logEvent("No text returned from upload");
    }
  } catch (err) {
    logEvent("Upload failed");
  } finally {
    uploadBtn.disabled = false;
  }
});
