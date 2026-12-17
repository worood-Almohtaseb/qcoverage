# Reproducible environment: same Python and package versions on any machine.
#   docker build -t qcoverage .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" qcoverage
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

COPY requirements.lock pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.lock && pip install --no-cache-dir --no-deps -e .

COPY config.yaml Makefile ./
COPY tests ./tests

CMD ["python", "-m", "qcoverage", "all"]
