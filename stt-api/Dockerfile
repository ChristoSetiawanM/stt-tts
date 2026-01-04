FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY main.py .

RUN pip3 install --no-cache-dir faster-whisper fastapi[standard] websockets pandas

CMD ["fastapi", "run", "main.py", "--port", "80", "--reload"]