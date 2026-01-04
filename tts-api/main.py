from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, Request
from fastapi.responses import StreamingResponse, FileResponse
from piper import PiperVoice, SynthesisConfig
from typing import Annotated
import logging
import wave
import io
import os
import time

model = None
MODEL_PATH = "/app/model/id_ID-news_tts-medium.onnx"
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logger = logging.getLogger("uvicorn")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    logger.info("Loading piper voice model.")
    model = PiperVoice.load(MODEL_PATH)
    yield

    if app.state.response_times:
        avg_time = sum(app.state.response_times) / len(app.state.response_times)
        logger.info(f"--- TTS Performance Report ---")
        logger.info(f"Total Syntheses: {len(app.state.response_times)}")
        logger.info(f"Average Synthesis Time: {avg_time:.4f} seconds")
        logger.info(f"------------------------------")
    else:
        logger.info(f"No payloads were processed")

app = FastAPI(lifespan=lifespan)
app.state.response_times = []

def generate_chunk(text: str):
    if model is None:
        raise RuntimeError("Model not loaded")
    filename = f"{time.time_ns()}.wav"
    file_path = os.path.join(OUTPUT_DIR, filename)
    with wave.open(file_path, "wb") as wav_file:
        model.synthesize_wav(text, wav_file)
        
    return file_path

@app.get("/convert-text-to-speech")
async def convert_text_to_speech(request: Request, text: Annotated[str, Query(min_length=1)]):
    start_time = time.perf_counter()
    file_path = generate_chunk(text)

    duration = time.perf_counter() - start_time
    request.app.state.response_times.append(duration)
    
    logger.info(f"Synthesized '{text[:20]}...' in {duration:.4f}s")
    os.system(f"paplay {file_path}")
    return FileResponse( 
        path=file_path,
        media_type="audio/wav",
        filename="speech.wav"
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
