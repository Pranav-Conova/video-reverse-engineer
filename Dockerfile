FROM python:3.12-slim

# Node.js is required so yt-dlp can solve YouTube's signature challenges.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the package with the OCR and fetch extras. ffmpeg is bundled via
# imageio-ffmpeg, so no system ffmpeg is needed.
COPY . .
RUN pip install --no-cache-dir ".[ocr,fetch]"

WORKDIR /work
ENTRYPOINT ["editast"]