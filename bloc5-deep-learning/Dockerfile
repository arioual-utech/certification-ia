FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/cache/huggingface

# Dépendances d'abord (couche mise en cache tant que pyproject/uv.lock ne changent pas), sans les outils de dev
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

# Modèle choisi au lancement : MODEL_REPO (dépôt Hugging Face) et MODEL_TYPE (barthez | qwen).
# Dépôt privé : passer HF_TOKEN. Les poids sont téléchargés au démarrage dans /cache (monter un volume pour les garder).
EXPOSE 8000
HEALTHCHECK --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD [".venv/bin/uvicorn", "crsimp.api:app", "--host", "0.0.0.0", "--port", "8000"]
