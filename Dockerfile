FROM python:3.12-slim

# Tesseract with Persian data for OCR of scanned PDFs / images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fas tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ocr.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ocr.txt
COPY . .

# Database and uploaded files live in a volume, separate from the code.
ENV ORGMIND_DATA_DIR=/data \
    OLLAMA_BASE_URL=http://host.docker.internal:11434
VOLUME /data
EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "orgmind/dashboard.py", \
     "--server.address=0.0.0.0", "--server.port=8501"]
