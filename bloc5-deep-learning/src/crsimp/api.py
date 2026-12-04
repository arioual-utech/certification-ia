"""API de simplification (FastAPI) + interface de démonstration (Gradio montée sur /ui).

Lancement : uv run uvicorn crsimp.api:app --port 8000
Swagger   : http://localhost:8000/docs
Démo      : http://localhost:8000/ui
"""

import time
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI
from pydantic import BaseModel, Field

from crsimp.inference import depuis_env

AVERTISSEMENT = ("Cette reformulation est générée automatiquement et peut contenir des erreurs. "
                 "Elle ne remplace pas l'avis de votre médecin : parlez-en avec lui.")
etat = {}


@asynccontextmanager
async def lifespan(_app):
    etat["modele"] = depuis_env()   # chargé une seule fois au démarrage, pas à chaque requête
    yield


class Requete(BaseModel):
    texte: str = Field(min_length=1, max_length=5000, examples=[
        "Le scanner thoracique ne retrouve pas d'épanchement pleural. Absence d'adénopathie médiastinale."])


class Phrase(BaseModel):
    source: str
    simplifiee: str


class Reponse(BaseModel):
    texte_simplifie: str
    phrases: list[Phrase]
    avertissement: str
    modele: str
    duree_s: float


app = FastAPI(title="Simplificateur de comptes rendus médicaux", lifespan=lifespan,
              description="Réécrit un texte médical français en langage compréhensible par un patient.")


@app.get("/health")
def health():
    m = etat.get("modele")
    return {"statut": "ok" if m else "chargement", "modele": m.depot if m else None}


@app.post("/simplify", response_model=Reponse)
def simplify(req: Requete):
    debut = time.perf_counter()
    m = etat["modele"]
    phrases = m.texte(req.texte)
    return Reponse(texte_simplifie=" ".join(p["simplifiee"] for p in phrases), phrases=phrases,
                   avertissement=AVERTISSEMENT, modele=m.depot, duree_s=round(time.perf_counter() - debut, 2))


def _demo(texte: str):
    r = simplify(Requete(texte=texte))
    return r.texte_simplifie, [[p.source, p.simplifiee] for p in r.phrases], r.avertissement


demo = gr.Interface(
    fn=_demo,
    inputs=gr.Textbox(lines=8, label="Compte rendu médical"),
    outputs=[gr.Textbox(label="Version patient"),
             gr.Dataframe(headers=["Phrase d'origine", "Phrase simplifiée"], label="Détail phrase par phrase", wrap=True),
             gr.Markdown()],
    title="Simplificateur de comptes rendus médicaux",
    examples=[["Le scanner thoracique ne retrouve pas d'épanchement pleural. Absence d'adénopathie médiastinale. "
               "Nodule pulmonaire du lobe supérieur droit de 4 mm, à contrôler à 12 mois."]],
    flagging_mode="never",
)
app = gr.mount_gradio_app(app, demo, path="/ui")
