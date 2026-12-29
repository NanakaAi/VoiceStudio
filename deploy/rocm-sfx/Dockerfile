ARG BASE_IMAGE=ghcr.io/debpalash/voicestudio@sha256:d262d9104925a5270e8f68a4cfb678f8b866626321b735ee7edaf0f20e6af189
FROM ${BASE_IMAGE}

ENV OMNIVOICE_MOSS_SFX_DIR=/opt/moss
# Overlay only the matching release. Other versions may change the installer contract.
RUN --mount=type=bind,source=pyproject.toml,target=/build-project.toml \
    python -c "from pathlib import Path; assert Path('/app/pyproject.toml').read_bytes() == Path('/build-project.toml').read_bytes(), 'Base image mismatch'"

COPY LICENSE manifest.json /opt/moss/
RUN --mount=type=bind,source=vendor,target=/build-wheels \
    echo "7c70eb532015cd2f9adb53f101fb6c7945988d023a085d127d1573dc49dd0083  /build-wheels/ftfy-6.3.1-py3-none-any.whl" | sha256sum -c && \
    python -m pip install --no-index --no-deps --no-compile --no-cache-dir --target=/opt/moss /build-wheels/ftfy-6.3.1-py3-none-any.whl
RUN --mount=type=bind,source=moss_soundeffect_v2,target=/upstream \
    --mount=type=bind,source=src/prepare_moss.py,target=/prepare_moss.py \
    cp -r /upstream /opt/moss/moss_soundeffect_v2 && \
    cd /opt/moss && python /prepare_moss.py
COPY src/decoder.py src/rocm_audio.py src/rocm_inference.py /opt/moss/
RUN chmod -R a+rX /opt/moss && rm -rf /app/frontend/dist
COPY backend/ /app/backend/
COPY frontend/dist/ /app/frontend/dist/
ARG BUILD_COMMIT
ENV OMNIVOICE_BUILD_COMMIT=${BUILD_COMMIT}
LABEL org.opencontainers.image.source="https://github.com/NanakaAi/VoiceStudio" \
      org.opencontainers.image.revision="${BUILD_COMMIT}"
