FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Build tools needed if pybullet compiles from source on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install slim headless runtime dependencies (excludes desktop PySide6/Qt)
RUN pip install --upgrade pip setuptools wheel && \
    pip install \
      "numpy>=2.0,<3.0" \
      "scipy>=1.13,<2.0" \
      "pybullet>=3.2.7" \
      "fastapi>=0.115" \
      "uvicorn>=0.32" \
      "pydantic>=2.0"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-deps --no-build-isolation -e .

# Run as non-root user (recommended by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user

EXPOSE 7860

CMD ["uvicorn", "roboarm_x.web.server:app", "--host", "0.0.0.0", "--port", "7860"]
