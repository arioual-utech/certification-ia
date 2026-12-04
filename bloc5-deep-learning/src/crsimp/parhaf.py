"""Corpus PARHAF-conclusion-annotated (HealthDataHub, CC-BY 4.0) : compte rendu -> conclusion.

Comptes rendus de patients fictifs rédigés par des internes ; la conclusion de chaque compte rendu est
repérée par un span. On en fait des paires (compte rendu sans sa conclusion, conclusion).
Les fichiers sont téléchargés à une révision figée et leur SHA-256 est comparé à celui publié par le Hub.
"""

import hashlib
import re

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

DEPOT = "HealthDataHub/PARHAF-conclusion-annotated"
REVISION = "9872530b0ebdfb56cd4b6a461a190b8d801f14c2"
MAX_TOKENS_CR = 1536            # au-delà, on garde le début et la fin du compte rendu
_ENTETE = re.compile(r"^\s*conclusions?\s*:?[ \t]*\n", re.I)


def _parquet(chemin: str, empreintes: dict[str, str]) -> pd.DataFrame:
    fichier = hf_hub_download(DEPOT, chemin, repo_type="dataset", revision=REVISION)
    with open(fichier, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != empreintes[chemin]:
        raise ValueError(f"{chemin} modifié : SHA-256 {sha} au lieu de {empreintes[chemin]}")
    return pd.read_parquet(fichier)


def paires(meta: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par compte rendu : le texte sans la conclusion, et la conclusion sans son titre."""
    uniques = spans.groupby("report").filter(lambda g: len(g) == 1)   # 5 comptes rendus à plusieurs spans : écartés
    d = meta.merge(uniques, on="report")
    return pd.DataFrame({
        "report": d["report"],
        "patient": d["report"].str.split("_").str[0],
        "compte_rendu": [(t[:b] + t[e:]).strip() for t, b, e in zip(d["full_text"], d["begin"], d["end"])],
        "conclusion": [_ENTETE.sub("", t[b:e]).strip() for t, b, e in zip(d["full_text"], d["begin"], d["end"])],
    })


def nettoyer(df: pd.DataFrame, train: bool) -> pd.DataFrame:
    """Retire les conclusions vides ; dans le train, aussi celles recopiées mot pour mot dans le compte rendu
    (le modèle apprendrait à recopier au lieu de synthétiser)."""
    garder = df["conclusion"].str.len() > 0
    if train:
        garder &= pd.Series([c[:60] not in cr for c, cr in zip(df["conclusion"], df["compte_rendu"])], index=df.index)
    return df[garder].reset_index(drop=True)


def charger_parhaf(part_validation: float = 0.1, seed: int = 42) -> dict[str, pd.DataFrame]:
    """train / validation (patients tirés au hasard dans le train officiel) / test (= dev officiel, annoté à la main)."""
    info = HfApi().dataset_info(DEPOT, revision=REVISION, files_metadata=True)
    empreintes = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    officiels = {
        split: paires(_parquet(f"data/document_metadata/document_metadata_{split}.parquet", empreintes),
                      _parquet(f"data/spans/spans_{split}.parquet", empreintes))
        for split in ["train", "dev"]
    }
    test = officiels["dev"]
    train = officiels["train"][~officiels["train"]["patient"].isin(test["patient"])]   # 5 patients communs : retirés du train
    patients_val = train["patient"].drop_duplicates().sample(frac=part_validation, random_state=seed)
    val = train["patient"].isin(patients_val)
    return {"train": nettoyer(train[~val], True), "validation": nettoyer(train[val], True),
            "test": nettoyer(test, False)}


def prompt(compte_rendu: str, tok) -> str:
    """Même mise en forme à l'entraînement et dans l'API. Compte rendu trop long : début + fin."""
    ids = tok(compte_rendu, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_TOKENS_CR:
        moitie = MAX_TOKENS_CR // 2
        compte_rendu = tok.decode(ids[:moitie]) + "\n[...]\n" + tok.decode(ids[-moitie:])
    return f"Compte rendu :\n{compte_rendu}\n\nConclusion :\n"


if __name__ == "__main__":
    meta = pd.DataFrame({"report": ["A-1_CRH"], "full_text": ["Examen.\nConclusion :\nPneumopathie.\nDr X"]})
    spans = pd.DataFrame({"report": ["A-1_CRH"], "begin": [8], "end": [35]})
    p = paires(meta, spans).iloc[0]
    assert p["conclusion"] == "Pneumopathie." and p["compte_rendu"] == "Examen.\nDr X" and p["patient"] == "A-1", p
    s = charger_parhaf()
    print({k: len(v) for k, v in s.items()})
    assert not set(s["test"]["patient"]) & set(s["train"]["patient"]), "patient commun test / train"
