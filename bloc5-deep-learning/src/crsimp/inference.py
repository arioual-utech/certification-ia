"""Chargement du modèle entraîné et simplification d'un texte complet (découpé en phrases)."""

import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from crsimp.modeles import MAX_LENGTH, QWEN, messages, tokenizer_barthez

# Découpe après . ! ? suivi d'un espace et d'une majuscule, ou à chaque retour à la ligne.
_FIN_DE_PHRASE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý])|\n+")


def decouper(texte: str) -> list[str]:
    return [p.strip() for p in _FIN_DE_PHRASE.split(texte) if p and p.strip()]


class Simplifieur:
    """`type_modele` = "barthez" (dépôt du modèle complet) ou "qwen" (dépôt des adaptateurs LoRA)."""

    def __init__(self, depot: str, type_modele: str, base: str = QWEN):
        self.depot, self.type_modele = depot, type_modele
        if type_modele == "barthez":
            self.tok = tokenizer_barthez()
            self.model = AutoModelForSeq2SeqLM.from_pretrained(depot)
        elif type_modele == "qwen":
            from peft import PeftModel  # import tardif : inutile pour BARThez
            self.tok = AutoTokenizer.from_pretrained(base, padding_side="left")
            self.model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), depot).merge_and_unload()
        else:
            raise ValueError(f"type_modele inconnu : {type_modele}")
        self.model.eval()

    @torch.no_grad()
    def phrases(self, phrases: list[str]) -> list[str]:
        if not phrases:
            return []
        if self.type_modele == "barthez":
            enc = self.tok(phrases, max_length=MAX_LENGTH, truncation=True, padding=True, return_tensors="pt")
            out = self.model.generate(**enc, num_beams=4, max_new_tokens=MAX_LENGTH)
        else:
            prompts = [self.tok.apply_chat_template(messages(p), tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False) for p in phrases]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            out = self.model.generate(**enc, max_new_tokens=MAX_LENGTH, do_sample=False)[:, enc["input_ids"].shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]

    def texte(self, texte: str) -> list[dict]:
        sources = decouper(texte)
        return [{"source": s, "simplifiee": c} for s, c in zip(sources, self.phrases(sources))]


def depuis_env() -> Simplifieur:
    """Configuration par variables d'environnement (Docker). Par défaut : BARThez non fine-tuné, pour tester la chaîne."""
    return Simplifieur(os.environ.get("MODEL_REPO", "moussaKam/barthez"), os.environ.get("MODEL_TYPE", "barthez"))


if __name__ == "__main__":
    assert decouper("Scanner normal. Pas de lésion.\nConclusion : RAS") == ["Scanner normal.", "Pas de lésion.", "Conclusion : RAS"]
    assert decouper("Dose de 2.5 mg. Contrôle à J7.") == ["Dose de 2.5 mg.", "Contrôle à J7."]
    print("ok")
