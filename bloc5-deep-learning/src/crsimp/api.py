"""API de vulgarisation de comptes rendus (FastAPI) + interface de démonstration (Gradio montée sur /ui).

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
    etat["pipeline"] = depuis_env()   # chargé une seule fois au démarrage, pas à chaque requête
    yield


EXEMPLE = """COMPTE RENDU D'HOSPITALISATION
Motif : dyspnée fébrile.
Patient de 72 ans, BPCO stade 2, hospitalisé pour toux productive et fièvre à 38,9 °C depuis 3 jours.
Biologie : CRP 182 mg/L, leucocytes 14 G/L. Radiographie thoracique : opacité alvéolaire du lobe inférieur droit.
Antigénurie pneumocoque positive. Traitement par amoxicilline 1 g x 3/j, évolution favorable en 48 h.
Sortie à J5, relais per os pour une durée totale de 7 jours. Radiographie de contrôle à 6 semaines."""


class Requete(BaseModel):
    texte: str = Field(min_length=1, max_length=20000, examples=[EXEMPLE])


class Mot(BaseModel):
    mot: str
    proba: float = Field(description="probabilité du token le moins sûr du mot")
    repris: bool = Field(description="mot déjà présent dans le texte d'entrée de l'étape")


class Reponse(BaseModel):
    conclusion_medecin: str
    version_patient: str
    chiffres_non_verifies: list[str]
    confiance_conclusion: int = Field(ge=1, le=5, description="certitude du modèle (pas exactitude), 1 à 5")
    confiance_patient: int = Field(ge=1, le=5, description="certitude du modèle (pas exactitude), 1 à 5")
    mots_conclusion: list[Mot]
    mots_patient: list[Mot]
    avertissement: str
    modeles: list[str]
    duree_s: float


app = FastAPI(title="Comptes rendus médicaux expliqués au patient", lifespan=lifespan,
              description="Étape 1 : compte rendu -> conclusion médecin (LoRA fine-tuné sur PARHAF). "
                          "Étape 2 : conclusion -> explication pour le patient.")


@app.get("/health")
def health():
    p = etat.get("pipeline")
    return {"statut": "ok" if p else "chargement", "modeles": [p.depot_conclusion, p.modele_patient] if p else None}


@app.post("/simplify", response_model=Reponse)
def simplify(req: Requete):
    debut = time.perf_counter()
    p = etat["pipeline"]
    r = p(req.texte)
    return Reponse(conclusion_medecin=r["conclusion"], version_patient=r["version_patient"],
                   chiffres_non_verifies=r["chiffres_non_verifies"],
                   confiance_conclusion=r["confiance_conclusion"], confiance_patient=r["confiance_patient"],
                   mots_conclusion=r["mots_conclusion"], mots_patient=r["mots_patient"], avertissement=AVERTISSEMENT,
                   modeles=[p.depot_conclusion, p.modele_patient], duree_s=round(time.perf_counter() - debut, 2))


HESITANT, AJOUTE = "hésitant (proba < 50 %)", "ajouté (absent de l'entrée)"
COULEURS = {HESITANT: "red", AJOUTE: "orange"}
LEGENDE = ("**Lecture.** La note de 1 à 5 mesure la *certitude* du modèle (moyenne géométrique des probabilités "
           "de ses mots), pas leur exactitude : un modèle peut se tromper avec assurance. "
           "Surlignés : en rouge les mots où il hésitait, en orange ceux qu'il a introduits ; "
           "non surlignés : mots repris du texte d'entrée.")


def _surligner(mots: list[Mot]) -> list[tuple[str, str | None]]:
    from crsimp.inference import SEUIL_HESITATION
    return [(m.mot, HESITANT if m.proba < SEUIL_HESITATION else None if m.repris else AJOUTE) for m in mots]


def _etoiles(n: int) -> str:
    return f"{'★' * n}{'☆' * (5 - n)} {n}/5"


def _demo(texte: str):
    r = simplify(Requete(texte=texte))
    alerte = f"**Chiffres absents du compte rendu, à vérifier :** {', '.join(r.chiffres_non_verifies)}\n\n" \
        if r.chiffres_non_verifies else ""
    confiance = (f"**Certitude du modèle** — étape 1 : {_etoiles(r.confiance_conclusion)} · "
                 f"étape 2 : {_etoiles(r.confiance_patient)}\n\n")
    return (_surligner(r.mots_conclusion), _surligner(r.mots_patient),
            confiance + alerte + LEGENDE + "\n\n" + r.avertissement + f"\n\n_{r.duree_s} s_")


demo = gr.Interface(
    fn=_demo,
    inputs=gr.Textbox(lines=12, label="Compte rendu médical"),
    outputs=[gr.HighlightedText(label="Étape 1 : conclusion (médecin)", color_map=COULEURS, show_legend=True),
             gr.HighlightedText(label="Étape 2 : explication (patient)", color_map=COULEURS, show_legend=True),
             gr.Markdown()],
    title="Comptes rendus médicaux expliqués au patient",
    examples=[[EXEMPLE]],
    flagging_mode="never",
)
app = gr.mount_gradio_app(app, demo, path="/ui")
