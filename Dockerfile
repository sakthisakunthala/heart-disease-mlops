FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY models/ models/
COPY processed.cleveland.data .

EXPOSE 8000

CMD ["uvicorn", "src.heart_disease_model.app:app", "--host", "0.0.0.0", "--port", "8000"]
