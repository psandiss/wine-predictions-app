FROM python:3.12-slim

WORKDIR /app

# Define o PYTHONPATH para o Python localizar a estrutura interna de pacotes
ENV PYTHONPATH="/app/src:/app"

# Copia os arquivos do Poetry e o README
COPY pyproject.toml poetry.lock* README.md* /app/

RUN pip install poetry && \
    poetry config virtualenvs.create false && \
    poetry install --without dev --no-root

COPY . /app/

RUN poetry add mlflow uvicorn

EXPOSE 8000 5000

ENV MLFLOW_TRACKIN_URI=http://localhost:5000

CMD ["sh", "-c", "mlflow ui --host 0.0.0.0 & uvicorn wine_project.app:app --host 0.0.0.0 --port 8000"]

