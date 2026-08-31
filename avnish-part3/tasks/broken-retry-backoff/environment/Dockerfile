FROM python:3.11-slim
RUN apt-get update && apt-get install -y \
    build-essential=12.9 \
    libssl-dev=3.0.11-1~deb12u2
COPY repo/ /app
WORKDIR /app
RUN pip install -e .
