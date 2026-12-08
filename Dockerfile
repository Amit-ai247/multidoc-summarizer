FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Run as a non-root user.
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /home/user/app

# Only the API dependencies: no torch and no local model, because a free
# container cannot hold BART in memory. The hosted demo calls an API instead.
COPY --chown=user requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

COPY --chown=user . .

# Rate-limit counters live in process memory, so run exactly ONE worker.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
