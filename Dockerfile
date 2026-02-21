FROM python:3.11-slim

# System dependencies for librosa/scipy/ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY backend/ ./backend/

# Copy frontend so FastAPI can serve it as static files
# main.py looks for: Path(__file__).parent.parent / "frontend" = /app/frontend
COPY frontend/ ./frontend/

# Run from backend dir so local imports (detectors, etc.) resolve correctly
WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
