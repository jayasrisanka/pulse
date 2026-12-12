FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image small; the rest comes from PyPI.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app ./app
# Train at build time (about 3 minutes, deterministic) so the container starts instantly.
RUN python -m app.train

RUN useradd --create-home pulse
USER pulse
EXPOSE 8300
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8300/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8300"]
