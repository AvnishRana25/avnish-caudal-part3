FROM python:3.12-slim
COPY repo/ /app
WORKDIR /app
RUN pip install -e . && pip install pytest hypothesis
