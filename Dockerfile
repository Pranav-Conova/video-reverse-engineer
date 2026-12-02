FROM python:3.12-slim

# libgl1, libglib2.0-0: the full opencv-python build pulled in by the `ocr`
# extra needs them, and the slim image doesn't ship them.
# libatomic1: the Node binary copied below links it on some architectures; the
# official Node image installs it too.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# Node.js: yt-dlp runs it to solve YouTube's signature challenges. yt-dlp-ejs
# needs Node >= 22 and Debian's package is older, so copy the official binary.
COPY --from=node:22-slim /usr/local/bin/node /usr/local/bin/node

# HOME: editast and yt-dlp cache under ~, which must be writable for any user ID
# passed with `docker run --user`.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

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
