# Stage 1: Build dependencies
FROM python:3.12-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies to user directory to preserve cache
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Final runtime image
FROM python:3.12-slim AS runner

WORKDIR /app

# Install runtime dependencies (like libpq for postgres connection and curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application source code
COPY . .

# Set environment paths and disable buffer
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Expose potential service ports
EXPOSE 8000
EXPOSE 8501
EXPOSE 5000

# Default entrypoint starts the FastAPI service
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
