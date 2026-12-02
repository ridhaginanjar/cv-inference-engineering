FROM python:3.12-slim

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser \ 
  && mkdir -p /app/model \ 
  && chown appuser:appuser /app/model

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8000

CMD ["fastapi", "run", "app/main.py","--host", "0.0.0.0", "--port", "8000"]