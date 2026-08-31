FROM python:3.11-slim@sha256:0e1f9d2ad4a2a8f4a1bd4dd0f1c2f3f8a6d5c4b3a29180706050403020100091
COPY repo/ /app
WORKDIR /app
RUN pip install --no-cache-dir -e . && pip install --no-cache-dir pytest==8.2.0
