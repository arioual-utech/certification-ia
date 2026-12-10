# Comptes rendus médicaux expliqués au patient

Transforme un compte rendu médical français en explication compréhensible par le patient, en 2 étapes :

1. **compte rendu → conclusion médecin** : LLM 1.7B fine-tuné en LoRA sur PARHAF (conclusions rédigées par des internes) ;
2. **conclusion → explication patient** : Qwen3-4B avec consigne (pas de données humaines disponibles pour entraîner cette étape).

Projet de certification RNCP38616, bloc BC05 (deep learning).

## Démarche

| Quoi | Où | Exécution |
|---|---|---|
| Données PARHAF, choix du modèle (PARTAGES-Qwen3-1.7B vs Qwen3-1.7B-Base), LoRA, évaluation des 2 étapes, grille humaine | [`notebook.ipynb`](notebook.ipynb) | Colab T4, ~2 h 15 |
| API FastAPI + interface Gradio, image Docker | `src/crsimp/api.py`, `Dockerfile` | CPU |
| Itération 1 abandonnée : corpus CLEAR, les modèles recopiaient les comptes rendus | [`archives/iteration-1-clear/`](archives/iteration-1-clear/) | — |

Code partagé dans `src/crsimp/` : `parhaf.py` (téléchargement vérifié par SHA-256 ; `data.py` pour l'itération 1),
`metrics.py`, `inference.py` (pipeline), `api.py`.

## Données

- [PARHAF-conclusion-annotated](https://huggingface.co/datasets/HealthDataHub/PARHAF-conclusion-annotated) — HealthDataHub, CC-BY 4.0.
  Comptes rendus de patients fictifs rédigés par des internes ; test = dev officiel (108 comptes rendus annotés à la main).
- [CLEAR](http://natalia.grabar.free.fr/resources.php) — Cardon & Grabar, COLING 2020 (itération 1).

Téléchargées à chaque exécution à une version figée, jamais versionnées.

## Lancer l'API

Les adaptateurs LoRA sont dans un dépôt privé : `HF_TOKEN` est nécessaire. Environ 6 Go de RAM, 1 à 2 min par compte rendu sur CPU.

```bash
uv sync
HF_TOKEN=... uv run uvicorn crsimp.api:app --port 8000
```

Avec Docker :

```bash
docker build -t cr-patient .
docker run -p 8000:8000 -v crsimp-hf:/cache -e HF_TOKEN=... cr-patient
```

- Swagger : http://localhost:8000/docs
- Démo : http://localhost:8000/ui

Chaque réponse donne, pour les 2 étapes :
- une note de certitude de 1 à 5 : moyenne géométrique des probabilités des tokens générés. Elle mesure si le modèle hésite, pas s'il a raison ;
- le détail mot par mot (`mots_conclusion`, `mots_patient`) : probabilité et `repris` (le mot figure déjà dans le texte d'entrée de l'étape). La démo surligne en rouge les mots hésitants (< 50 %), en orange les mots introduits par le modèle.

Variables optionnelles : `CONCLUSION_REPO` (adaptateurs de l'étape 1 ; vide = modèle de base sans fine-tuning),
`CONCLUSION_BASE`, `PATIENT_MODEL`.

## Avertissement

Outil de démonstration entraîné sur des patients fictifs : les explications peuvent contenir des erreurs
et ne remplacent pas l'avis d'un médecin.
