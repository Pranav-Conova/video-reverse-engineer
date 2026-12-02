FROM python:3.12-slim

# Node.js is required so yt-dlp can solve YouTube's signature challenges.
# libgl1 and libglib2.0-0 are needed by the opencv-python build pulled in by
# the `ocr` extra (python:3.12-slim does not ship them).
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the package with the OCR and fetch extras. ffmpeg is bundled via
# imageio-ffmpeg, so no system ffmpeg is needed.
COPY . .
RUN pip install --no-cache-dir ".[ocr,fetch]"

WORKDIR /work
ENTRYPOINT ["editast"]