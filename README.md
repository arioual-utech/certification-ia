# Certification RNCP38616 — Concepteur développeur en intelligence artificielle

| Bloc | Dossier | Projet |
|---|---|---|
| BC03 — Machine learning | [`bloc3-machine-learning/`](bloc3-machine-learning/) | Prédire la victoire en partie classée League of Legends à partir du comportement du joueur ([notebook](bloc3-machine-learning/notebook.ipynb)) |
| BC05 — Deep learning | [`bloc5-deep-learning/`](bloc5-deep-learning/) | Expliquer un compte rendu médical au patient : fine-tuning LoRA (compte rendu → conclusion), reformulation, API FastAPI + Docker ([README](bloc5-deep-learning/README.md)) |

Chaque dossier est un projet Python indépendant (`uv sync` dans le dossier). Les données sont téléchargées à l'exécution
et les modèles entraînés sont hébergés sur le Hugging Face Hub : rien de lourd n'est versionné.
