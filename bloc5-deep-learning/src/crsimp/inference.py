"""Pipeline en 2 étapes : compte rendu -> conclusion médecin (modèle fine-tuné) -> version patient (LLM instruct)."""

import math
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crsimp.parhaf import prompt

BASE_CONCLUSION = "HealthDataHub/PARTAGES-Qwen3-1.7B-PDAPT-SLERP"
DEPOT_CONCLUSION = "Mavys44/partages-qwen3-1.7b-pdapt-slerp-lora-parhaf-conclusion"
MODELE_PATIENT = "Qwen/Qwen3-4B"   # le 1.7B confondait des termes médicaux lors des tests
MAX_TOKENS_SORTIE = 256

CONSIGNE_PATIENT = (
    "Tu expliques à un patient la conclusion de son compte rendu médical. "
    "Réécris-la en français simple, en phrases courtes, et explique chaque terme médical. "
    "Garde tous les chiffres, examens et traitements. N'ajoute aucune information, aucun conseil, aucun pronostic. "
    "Réponds directement par l'explication, sans introduction ni titre."
)
_NOMBRE = re.compile(r"\d+(?:[.,]\d+)?")
_MOT = re.compile(r"\w+")
SEUIL_HESITATION = 0.5


def _mots(texte: str) -> set[str]:
    return set(_MOT.findall(texte.lower()))


def note_confiance(probas: list[float]) -> int:
    """Certitude du modèle (pas exactitude) sur 1 à 5, d'après la moyenne géométrique des probabilités des tokens."""
    if not probas:
        return 1
    moyenne = math.exp(sum(math.log(max(p, 1e-9)) for p in probas) / len(probas))
    # ponytail: seuils fixés à la main ; les calibrer sur la grille d'évaluation humaine si on veut une échelle validée
    return 1 + sum(moyenne >= s for s in (0.5, 0.65, 0.8, 0.9))


def justifier(source: str, pieces: list[tuple[str, float]]) -> list[dict]:
    """Regroupe les tokens générés en mots : proba du mot = proba de son token le moins sûr ;
    `repris` = le mot figure déjà dans le texte d'entrée (sinon, le modèle l'a introduit)."""
    vus, mots = _mots(source), []
    for texte, proba in pieces:
        if mots and not texte[:1].isspace() and texte[:1].isalnum() and mots[-1]["mot"][-1:].isalnum():
            mots[-1]["mot"] += texte
            mots[-1]["proba"] = min(mots[-1]["proba"], proba)
        else:
            mots.append({"mot": texte, "proba": proba})
    for m in mots:
        m["proba"] = round(m["proba"], 3)
        # ponytail: mots de moins de 4 lettres (le, est, un…) comptés comme repris ; liste de mots vides si besoin
        cles = {w for w in _mots(m["mot"]) if len(w) >= 4 or w.isdigit()}
        m["repris"] = cles <= vus   # ponctuation : rien de neuf, comptée comme reprise
    return mots


def chiffres_absents(source: str, sortie: str) -> list[str]:
    """Nombres de la sortie introuvables dans la source : signalés au patient plutôt que cachés."""
    return sorted(set(_NOMBRE.findall(sortie)) - set(_NOMBRE.findall(source)))


class Pipeline:
    """`depot_conclusion` vide : étape 1 sans adaptateur (modèle de base), pour tester la chaîne."""

    def __init__(self, depot_conclusion: str = DEPOT_CONCLUSION, base_conclusion: str = BASE_CONCLUSION,
                 modele_patient: str = MODELE_PATIENT):
        self.depot_conclusion, self.modele_patient = depot_conclusion or base_conclusion, modele_patient
        self.tok1 = AutoTokenizer.from_pretrained(base_conclusion)
        self.m1 = AutoModelForCausalLM.from_pretrained(base_conclusion)
        if depot_conclusion:
            from peft import PeftModel
            self.m1 = PeftModel.from_pretrained(self.m1, depot_conclusion).merge_and_unload()
        self.m1.eval()
        self.tok2 = AutoTokenizer.from_pretrained(modele_patient)
        self.m2 = AutoModelForCausalLM.from_pretrained(modele_patient, dtype=torch.bfloat16).eval()   # bf16 : 8 Go au lieu de 16

    @torch.no_grad()
    def _generer(self, tok, model, texte: str) -> tuple[str, list[tuple[str, float]]]:
        """Texte généré + morceaux de texte avec la probabilité du token choisi (décodage glouton)."""
        enc = tok(texte, return_tensors="pt", add_special_tokens=False)
        out = model.generate(**enc, max_new_tokens=MAX_TOKENS_SORTIE, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             output_scores=True, return_dict_in_generate=True)
        probas = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0].exp().tolist()
        ids = out.sequences[0, enc["input_ids"].shape[1]:].tolist()
        pieces, avant, p_min = [], "", 1.0
        for i, (t, p) in enumerate(zip(ids, probas)):
            if t in tok.all_special_ids:
                continue
            p_min = min(p_min, p)
            courant = tok.decode(ids[:i + 1], skip_special_tokens=True)
            if courant.endswith("\ufffd"):   # caractère UTF-8 coupé entre deux tokens : attendre la suite
                continue
            pieces.append((courant[len(avant):], p_min))
            avant, p_min = courant, 1.0
        if pieces:
            pieces[0] = (pieces[0][0].lstrip(), pieces[0][1])
        return "".join(t for t, _ in pieces).strip(), pieces

    def conclure(self, compte_rendu: str) -> tuple[str, list[tuple[str, float]]]:
        return self._generer(self.tok1, self.m1, prompt(compte_rendu, self.tok1))

    def vulgariser(self, conclusion: str) -> tuple[str, list[tuple[str, float]]]:
        msgs = [{"role": "user", "content": f"{CONSIGNE_PATIENT}\n\nConclusion :\n{conclusion}"}]
        texte = self.tok2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self._generer(self.tok2, self.m2, texte)

    def __call__(self, compte_rendu: str) -> dict:
        conclusion, pieces1 = self.conclure(compte_rendu)
        patient, pieces2 = self.vulgariser(conclusion)
        return {"conclusion": conclusion, "version_patient": patient,
                "chiffres_non_verifies": chiffres_absents(compte_rendu, conclusion + " " + patient),
                "confiance_conclusion": note_confiance([p for _, p in pieces1]),
                "confiance_patient": note_confiance([p for _, p in pieces2]),
                "mots_conclusion": justifier(compte_rendu, pieces1),
                "mots_patient": justifier(conclusion, pieces2)}


def depuis_env() -> Pipeline:
    """Configuration par variables d'environnement (Docker) ; HF_TOKEN pour le dépôt privé des adaptateurs."""
    return Pipeline(os.environ.get("CONCLUSION_REPO", DEPOT_CONCLUSION),
                    os.environ.get("CONCLUSION_BASE", BASE_CONCLUSION),
                    os.environ.get("PATIENT_MODEL", MODELE_PATIENT))


if __name__ == "__main__":
    assert chiffres_absents("nodule de 4 mm", "nodule de 4 mm, contrôle à 12 mois") == ["12"]
    assert [note_confiance([p]) for p in (0.3, 0.6, 0.7, 0.85, 0.95)] == [1, 2, 3, 4, 5]
    mots = justifier("Nodule pulmonaire", [("Nod", 0.9), ("ule", 0.4), (" bénin", 0.95), (".", 0.99)])
    assert [(m["mot"], m["proba"], m["repris"]) for m in mots] == [
        ("Nodule", 0.4, True), (" bénin", 0.95, False), (".", 0.99, True)], mots
    print("ok")
