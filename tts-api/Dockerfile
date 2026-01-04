FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \ 
    pulseaudio-utils \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir piper-tts fastapi[standard] pandas

COPY main.py .

CMD ["fastapi", "run", "main.py", "--port", "80", "--reload"]