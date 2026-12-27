FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY comparison.py evaluator.py index.html tasks.json ./
USER 10001:10001
CMD ["uvicorn","evaluator:app","--host","0.0.0.0","--port","8000"]
