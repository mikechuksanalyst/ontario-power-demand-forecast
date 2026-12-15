FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
ENV PORT=8000 PUBLISHED_SOURCE=remote
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ontario_demand.app.api:app --host 0.0.0.0 --port ${PORT}"]
