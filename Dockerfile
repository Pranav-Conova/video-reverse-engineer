FROM python:3.12-slim

# nodejs: yt-dlp runs it to solve YouTube's signature challenges.
# libgl1, libglib2.0-0: the full opencv-python build pulled in by the `ocr`
# extra needs them, and the slim image doesn't ship them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# XDG_CACHE_HOME: a writable cache for any user ID passed with `docker run --user`.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XDG_CACHE_HOME=/tmp/.cache

WORKDIR /src

# Install the package with the OCR and fetch extras. ffmpeg is bundled via
# imageio-ffmpeg, so no system ffmpeg is needed. yt-dlp's `default` extra adds
# yt-dlp-ejs, the scripts it runs in Node.js for YouTube.
COPY pyproject.toml README.md LICENSE ./
COPY editast ./editast
RUN pip install ".[ocr,fetch]" "yt-dlp[default]" \
    && rm -rf /src

WORKDIR /work
ENTRYPOINT ["editast"]
CMD ["--help"]
