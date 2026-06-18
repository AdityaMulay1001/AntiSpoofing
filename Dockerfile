# ─── Base image ───────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ─── System dependencies (OpenCV needs these) ─────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ─── Working directory ────────────────────────────────────────────────────────
WORKDIR /app

# ─── Install Python dependencies ──────────────────────────────────────────────
COPY requirements.txt .
# Install everything except torchvision (pin may be wrong), then install correct version
RUN pip install --no-cache-dir -r requirements.txt --ignore-requires-python || true && \
    pip install --no-cache-dir \
        "torch>=2.0.0" \
        "torchvision>=0.15.0" \
        "flask>=2.3.0" \
        "numpy>=1.23.0" \
        "opencv-python-headless>=4.8.0" \
        "Pillow>=9.0.0" \
        "werkzeug>=2.3.0"

# ─── Copy project files ───────────────────────────────────────────────────────

COPY . .

# ─── Expose port ──────────────────────────────────────────────────────────────
EXPOSE 9000

# ─── Run ──────────────────────────────────────────────────────────────────────
CMD ["python", "server.py"]