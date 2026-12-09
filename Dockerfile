# 1. Image de base avec Python 3.11
FROM python:3.11-slim

# 2. Dossier de travail dans le conteneur
WORKDIR /app

# 3. Installer les bibliothèques
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copier le code et le modèle
COPY app.py .
COPY model/ model/

# 5. Charger le modèle local
ENV MODEL_URI=model

# 6. Port de l'API
EXPOSE 8000

# 7. Démarrer l'API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]