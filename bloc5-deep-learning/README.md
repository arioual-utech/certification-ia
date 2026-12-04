# Simplificateur de comptes rendus médicaux

Réécrit un texte médical français en langage compréhensible par un patient.
Projet de certification RNCP38616, bloc BC05 (deep learning).

## Démarche

| Étape | Notebook | Où |
|---|---|---|
| Données : corpus CLEAR, nettoyage, EDA, tokenisation | `notebooks/01_donnees.ipynb` | local (CPU) |
| Fine-tuning complet de BARThez (encodeur-décodeur, 139 M) | `notebooks/02_finetune_barthez.ipynb` | Colab T4, ~10 min |
| Fine-tuning LoRA de Qwen3-1.7B (décodeur seul) | `notebooks/03_finetune_qwen3_lora.ipynb` | Colab T4, ~30 min |
| Comparaison, sécurité (chiffres), évaluation humaine, choix | `notebooks/04_evaluation.ipynb` | local (CPU) |

Le code partagé est dans `src/crsimp/` : `data.py` (téléchargement vérifié par SHA-256 + nettoyage),
`metrics.py` (SARI, BLEU, BERTScore, Kandel-Moles), `modeles.py`, `inference.py`, `api.py`.

## Données

[CLEAR](http://natalia.grabar.free.fr/resources.php) — Cardon & Grabar, *French Biomedical Text Simplification:
When Small and Precise Helps*, COLING 2020. Téléchargé à chaque exécution, jamais versionné.

## Lancer l'API

```bash
uv sync
MODEL_REPO=<compte-hf>/barthez-clear-simplification MODEL_TYPE=barthez HF_TOKEN=... \
  uv run uvicorn crsimp.api:app --port 8000
```

Avec Docker :

```bash
docker build -t cr-simplifier .
docker run -p 8000:8000 -v crsimp-hf:/cache \
  -e MODEL_REPO=<compte-hf>/barthez-clear-simplification -e MODEL_TYPE=barthez -e HF_TOKEN=... cr-simplifier
```

- Swagger : http://localhost:8000/docs
- Démo : http://localhost:8000/ui

`MODEL_TYPE=qwen` attend un dépôt d'adaptateurs LoRA (le modèle de base Qwen3-1.7B est téléchargé automatiquement).
Sans `MODEL_REPO`, l'API démarre avec BARThez non fine-tuné (utile pour tester la chaîne).

## Avertissement

Outil de démonstration : les reformulations peuvent contenir des erreurs et ne remplacent pas l'avis d'un médecin.
