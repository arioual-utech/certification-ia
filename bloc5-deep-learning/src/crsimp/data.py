"""Chargement et nettoyage du corpus CLEAR (Cardon & Grabar, COLING 2020).

Le corpus est téléchargé à chaque exécution depuis la page des auteurs, puis vérifié par
SHA-256 : on prouve ainsi qu'on travaille sur l'archive publiée, sans modification.
"""

import hashlib
import io
import re
import zipfile
from difflib import SequenceMatcher

import pandas as pd
import requests

CLEAR_URL = "http://natalia.grabar.free.fr/ress/corpus_coling.zip"
CLEAR_SHA256 = "2b4b35d319db095fba35e52784613ea7b54c0015c52e1a70ae0c72a515b128b9"
SPLITS = {"train": "train", "validation": "valid", "test": "test"}


def download_clear() -> dict[str, pd.DataFrame]:
    """Télécharge l'archive, vérifie son empreinte et renvoie les 3 splits officiels (source, cible)."""
    raw = requests.get(CLEAR_URL, timeout=120).content
    sha = hashlib.sha256(raw).hexdigest()
    if sha != CLEAR_SHA256:
        raise ValueError(f"Archive CLEAR modifiée : SHA-256 {sha} au lieu de {CLEAR_SHA256}")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        read = lambda name: z.read(name).decode("utf-8").splitlines()
        return {
            split: pd.DataFrame({"source": read(f"clear.{suffix}.src"), "cible": read(f"clear.{suffix}.dst")})
            for split, suffix in SPLITS.items()
        }


def detokenize(text: str) -> str:
    """CLEAR est pré-tokenisé (« l' anxiété , ») : on recolle la ponctuation et les apostrophes."""
    text = re.sub(r"\s+([,.)\]])", r"\1", text)      # espace avant , . ) ]
    text = re.sub(r"([(\[])\s+", r"\1", text)        # espace après ( [
    text = re.sub(r"(\w)['’]\s+", r"\1'", text)      # « l' anxiété » -> « l'anxiété »
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text[:1].upper() + text[1:] if text else text


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Détokenise puis retire les paires vides, identiques (rien à apprendre) et en double.

    Renvoie le DataFrame nettoyé et le nombre de lignes retirées par règle.
    """
    out = df.assign(source=df["source"].map(detokenize), cible=df["cible"].map(detokenize))
    retraits = {}
    for regle, regle_masque in [
        ("vide", lambda d: (d["source"] == "") | (d["cible"] == "")),
        ("identique", lambda d: d["source"].str.lower() == d["cible"].str.lower()),
        ("doublon", lambda d: d.duplicated(["source", "cible"])),
    ]:
        masque = regle_masque(out)
        retraits[regle] = int(masque.sum())
        out = out[~masque]
    return out.reset_index(drop=True), retraits


def similarite(a: str, b: str) -> float:
    """Part de caractères communs entre deux phrases (0 = rien en commun, 1 = identiques)."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def retirer_quasi_copies(df: pd.DataFrame, seuil: float = 0.9) -> pd.DataFrame:
    """Retire les paires dont la cible est presque une recopie de la source.

    À appliquer au train uniquement : ces paires apprennent au modèle que recopier est la stratégie la plus sûre.
    """
    garder = [similarite(s, c) <= seuil for s, c in zip(df["source"], df["cible"])]
    return df[garder].reset_index(drop=True)


def load_clean_clear() -> dict[str, pd.DataFrame]:
    """Raccourci pour les notebooks d'entraînement : splits officiels, nettoyés."""
    return {split: clean(df)[0] for split, df in download_clear().items()}


if __name__ == "__main__":
    assert detokenize("l' anxiété post-avc est fréquente , et ( parfois ) grave .") == \
        "L'anxiété post-avc est fréquente, et (parfois) grave."
    for split, df in load_clean_clear().items():
        print(split, len(df))
