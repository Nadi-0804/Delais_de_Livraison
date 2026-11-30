# Image de base légère alignée avec l'environnement de sérialisation MLflow (Python 3.13)
FROM python:3.13-slim

# Empêche Python d'écrire des fichiers .pyc et active le flush immédiat des logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    MLFLOW_MODEL_URI=models/mlflow_model \
    MODEL_METADATA_PATH=models/model_metadata.json

WORKDIR /app

# Installation des dépendances Python épinglées
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie uniquement du code de l'API et du modèle sérialisé
COPY app ./app
COPY models ./models

EXPOSE 8080

# Démarrage du serveur FastAPI avec Uvicorn (compatible Docker local & Google Cloud Run)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
