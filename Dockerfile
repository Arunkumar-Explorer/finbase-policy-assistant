FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF" CMAKE_BUILD_PARALLEL_LEVEL=2 OMP_NUM_THREADS=2 HF_HOME=/app/models
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
RUN useradd -m -u 1000 demo && mkdir /app/models && chown demo /app/models
COPY . .
USER demo
RUN python -c "from rag import MODEL,REPO,FILENAME,SentenceTransformer; from huggingface_hub import hf_hub_download; SentenceTransformer(MODEL); hf_hub_download(REPO,FILENAME)"
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","7860"]
