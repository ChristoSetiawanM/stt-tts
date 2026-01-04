# AI Voice Processing System using Docker in WSL2 (STT & TTS)

A dual-service architecture providing high-performance Speech-to-Text (STT) and Text-to-Speech (TTS) capabilities using FastAPI and Docker.

## 🏗 System Architecture

The system consists of two main microservices:
1.  **STT Service**: High-speed transcription using `faster-whisper` with GPU acceleration.
2.  **TTS Service**: Fast, local neural text-to-speech using `piper-tts` with PulseAudio integration.

---

## 🛠 Prerequisites

- **Docker & Docker Compose**
- **NVIDIA GPU** (for STT acceleration)
- **NVIDIA Container Toolkit** installed on the host.
- **WSL2 (Windows)**: Required for the `/mnt/wslg` PulseAudio mapping used in the TTS service.

---

## 🚀 Getting Started

### 1. Model Preparation
Place your models in the following directories:

* **STT**: Place Whisper model files in `./stt-api/model/` or just let STT main.py do it's job.
* **TTS**: Place your Piper ONNX model (e.g., `id_ID-news_tts-medium.onnx`) in `./tts-api/model/`

### 2. Environment Setup
The TTS service is configured to use **PulseAudio** for audio playback on the host. Ensure your user ID matches the `user: "1000:1000"` in `docker-compose.yml` or adjust accordingly.

### 3. Deployment
Run the following command to build and start both services:

```bash
docker-compose up --build
