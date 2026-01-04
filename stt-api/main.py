import numpy as np
import time
import logging
from faster_whisper import WhisperModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager
from fastapi.concurrency import run_in_threadpool
import signal
import os

MODEL_DIR_PATH = "./model"
SAMPLE_RATE = 16000
CHANNELS = 1
BYTES_PER_SAMPLE = 2
CHUNK_SECONDS = 6
OVERLAP_SECONDS = 0.5

CHUNK_SIZE = SAMPLE_RATE * BYTES_PER_SAMPLE * CHUNK_SECONDS
OVERLAP_SIZE = int(SAMPLE_RATE * BYTES_PER_SAMPLE * OVERLAP_SECONDS)

logger = logging.getLogger("uvicorn")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Faster-Whisper...")
    app.state.response_times = []
    try:
        app.state.model = WhisperModel(MODEL_DIR_PATH, device="cuda", compute_type="float16")
        logger.info("Model loaded on GPU (float16)")
    except Exception as e:
        logger.warning(f"GPU failed ({e}), falling back to CPU (int8)")
        app.state.model = WhisperModel(MODEL_DIR_PATH, device="cpu", compute_type="int8")
    
    yield
    
    if app.state.response_times:
        avg = sum(app.state.response_times) / len(app.state.response_times)
        logger.info(f"--- TTS Performance Report ---")
        logger.info(f"Total Transcribe: {len(app.state.response_times)} times.")
        logger.info(f"Average Transcribe Time: {avg:.4f}s")
        logger.info(f"------------------------------")

app = FastAPI(lifespan=lifespan)
app.state.response_times = []


async def process_audio(model, audio_bytes: bytearray):
    if len(audio_bytes) < 3200:
        return ""
        
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    
    segments, _ = await run_in_threadpool(
        model.transcribe, 
        audio_np, 
        language="id", 
        vad_filter=True,
        beam_size=3
    )
    
    text = "".join([s.text for s in segments]).strip()
    
    return text

@app.websocket('/stream-audio')
async def audio_stream(websocket: WebSocket):
    await websocket.accept()
        
    logger.info("ESP32 Client connected...")
    
    audio_buffer = bytearray()
    model = websocket.app.state.model

    try:
        while True:
            message = await websocket.receive()
            start_time = time.perf_counter()

            if message.get("type") == "websocket.disconnect":
                logger.info("Client requested disconnect.")
                break
                
            if "bytes" in message:
                audio_buffer.extend(message["bytes"])

                if len(audio_buffer) >= CHUNK_SIZE:
                    to_process = audio_buffer[:CHUNK_SIZE]
                    
                    text = await process_audio(model, to_process)
                    
                    if text:
                        await websocket.send_text(text)

                    del audio_buffer[:(CHUNK_SIZE - OVERLAP_SIZE)]
                    duration = time.perf_counter() - start_time
                    websocket.app.state.response_times.append(duration)
                    logger.info(f"[{len(app.state.response_times)} {duration:.4f}s] {text}")


            elif "text" in message and message["text"] == "EOS":
                logger.info("EOS received. Processing remaining buffer...")
                text = await process_audio(model, audio_buffer)
                if text:
                    await websocket.send_text(text)
                audio_buffer.clear()
                duration = time.perf_counter() - start_time
                websocket.app.state.response_times.append(duration)
                logger.info(f"[{len(app.state.response_times)} {duration:.4f}s] {text}")

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Stream Error: {e}")
    finally:
        audio_buffer.clear()