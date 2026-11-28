FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    CHROMA_DIR=/app/chroma_db \
    DATA_DIR=/app/data

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000 8501
# Backend by default; run the frontend with:
#   docker run -p 8501:8501 documind streamlit run frontend/app.py
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
