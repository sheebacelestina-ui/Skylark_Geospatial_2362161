FROM python:3.11.9-slim-bookworm

WORKDIR /workspace

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY solution ./solution
COPY schemas ./schemas
COPY validate_predictions.py sample_manifest.json sample_predictions.json README.md ./

ENTRYPOINT ["python", "-m", "solution.infer"]
CMD ["--help"]
