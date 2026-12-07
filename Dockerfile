# LungRisk API and Streamlit app. Research prototype, not for clinical use.
# Built and run by docker-compose.yml (docker compose up --build). Data, model weights
# and reports are never copied into the image: they are mounted at run time.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# libgomp1: OpenMP runtime for xgboost (and torch) on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (cached between code changes). CPU-only torch wheels keep the image
# small; set TORCH_INDEX=https://download.pytorch.org/whl/cu121 (or similar) for a GPU.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url "${TORCH_INDEX}" .

COPY api ./api
COPY app ./app
COPY configs ./configs

# Not root. data/, models/ and reports/ are mounted read-only; lungmask and torch hub
# downloads go to the cache volume (see docker-compose.yml).
RUN useradd --create-home --uid 1000 lungrisk \
    && mkdir -p /home/lungrisk/.cache /home/lungrisk/state \
    && chown -R lungrisk /home/lungrisk/.cache /home/lungrisk/state
USER lungrisk

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
