# Comptes rendus médicaux expliqués au patient

Transforme un compte rendu médical français en explication compréhensible par le patient, en 2 étapes :

1. **compte rendu → conclusion médecin** : LLM 1.7B fine-tuné en LoRA sur PARHAF (conclusions rédigées par des internes) ;
2. **conclusion → explication patient** : Qwen3-4B avec consigne (pas de données humaines disponibles pour entraîner cette étape).

Projet de certification RNCP38616, bloc BC05 (deep learning).

## Démarche

| Étape | Notebook | Où |
|---|---|---|
| Itération 1 — corpus CLEAR (phrases simplifiées) : données | `notebooks/01_donnees.ipynb` | local |
| Itération 1 — BARThez, fine-tuning complet | `notebooks/02_finetune_barthez.ipynb` | Colab T4 |
| Itération 1 — Qwen3-1.7B + LoRA | `notebooks/03_finetune_qwen3_lora.ipynb` | Colab T4 |
| Itération 1 — évaluation : les modèles recopient, CLEAR ne contient pas de comptes rendus | `notebooks/04_evaluation.ipynb` | local |
| Itération 2 — corpus PARHAF : compte rendu → conclusion | `notebooks/05_parhaf_donnees.ipynb` | local |
| Itération 2 — choix du modèle (PARTAGES-Qwen3-1.7B vs Qwen3-1.7B-Base) puis LoRA complet | `notebooks/06_finetune_conclusion.ipynb` | Colab T4, ~2 h |
| Itération 2 — évaluation du pipeline, grille humaine | `notebooks/07_evaluation_pipeline.ipynb` | local, ~30 min |

Code partagé dans `src/crsimp/` : `parhaf.py` et `data.py` (téléchargements vérifiés par SHA-256),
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

Variables optionnelles : `CONCLUSION_REPO` (adaptateurs de l'étape 1 ; vide = modèle de base sans fine-tuning),
`CONCLUSION_BASE`, `PATIENT_MODEL`.

## Avertissement

Outil de démonstration entraîné sur des patients fictifs : les explications peuvent contenir des erreurs
et ne remplacent pas l'avis d'un médecin.
