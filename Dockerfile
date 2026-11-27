FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

# Train first (python main.py train) and mount/copy artifacts/<experiment>/ into the image
# or mount it:  docker run -p 5000:5000 -v $(pwd)/artifacts:/app/artifacts <image>
EXPOSE 5000
CMD ["gunicorn", "-b", "0.0.0.0:5000", "--workers", "1", "--timeout", "120", "app:app"]
