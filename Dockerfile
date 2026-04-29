FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Cron-style invocation: container runs once, triages, exits.
# Schedule via the platform's cron (Fly machines, Railway cron, etc.)
CMD ["python", "-m", "src.run"]
