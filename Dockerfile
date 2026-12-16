# CPU image for reproducing ReviewGuard.
#   docker build -t reviewguard .
#   docker run --rm reviewguard                       # tests + paper-number check
#   docker run --rm -v "$PWD/results:/app/results" reviewguard \
#       python -m src.run_real_experiments --folds 5 --group-by product
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-dev.txt

COPY src/ src/
COPY tests/ tests/
COPY data/raw/yelpchi.csv data/raw/behavioral_features.csv data/raw/
COPY data/processed/yelpchi_real.parquet data/processed/
COPY results/metrics/ results/metrics/
COPY paper/tables/ paper/tables/

CMD ["sh", "-c", "python -m pytest -q && python -m src.verify_paper_numbers"]
