"""Pipeline en 2 étapes : compte rendu -> conclusion médecin (modèle fine-tuné) -> version patient (LLM instruct)."""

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
    def _generer(self, tok, model, texte: str) -> str:
        enc = tok(texte, return_tensors="pt", add_special_tokens=False)
        out = model.generate(**enc, max_new_tokens=MAX_TOKENS_SORTIE, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def conclure(self, compte_rendu: str) -> str:
        return self._generer(self.tok1, self.m1, prompt(compte_rendu, self.tok1))

    def vulgariser(self, conclusion: str) -> str:
        msgs = [{"role": "user", "content": f"{CONSIGNE_PATIENT}\n\nConclusion :\n{conclusion}"}]
        texte = self.tok2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self._generer(self.tok2, self.m2, texte)

    def __call__(self, compte_rendu: str) -> dict:
        conclusion = self.conclure(compte_rendu)
        patient = self.vulgariser(conclusion)
        return {"conclusion": conclusion, "version_patient": patient,
                "chiffres_non_verifies": chiffres_absents(compte_rendu, conclusion + " " + patient)}


def depuis_env() -> Pipeline:
    """Configuration par variables d'environnement (Docker) ; HF_TOKEN pour le dépôt privé des adaptateurs."""
    return Pipeline(os.environ.get("CONCLUSION_REPO", DEPOT_CONCLUSION),
                    os.environ.get("CONCLUSION_BASE", BASE_CONCLUSION),
                    os.environ.get("PATIENT_MODEL", MODELE_PATIENT))


if __name__ == "__main__":
    assert chiffres_absents("nodule de 4 mm", "nodule de 4 mm, contrôle à 12 mois") == ["12"]
    print("ok")
