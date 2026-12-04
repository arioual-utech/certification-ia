"""Métriques d'évaluation de la simplification.

- SARI : métrique de référence en simplification. Compare la sortie à la source ET à la référence :
  récompense les mots bien ajoutés, bien gardés et bien supprimés (0-100, plus haut = mieux).
- BLEU : recouvrement avec la référence. Mesure la proximité, pas la simplicité (un modèle qui recopie
  la source a souvent un bon BLEU) : à lire à côté du SARI, jamais seul.
- BERTScore F1 sortie vs source : le sens est-il conservé ? (sécurité médicale)
- Kandel-Moles : adaptation française de l'indice de lisibilité de Flesch (plus haut = plus facile).
"""

import re
from functools import cache

import evaluate

_VOYELLES = re.compile(r"[aeiouyàâäéèêëîïôöùûüÿœæ]+", re.IGNORECASE)


def _syllabes(mot: str) -> int:
    """Heuristique : un groupe de voyelles = une syllabe ; le « e » muet final ne compte pas."""
    mot = mot.lower()
    if len(mot) > 2 and mot.endswith(("e", "es", "ent")) and not mot.endswith(("ée", "ées")):
        mot = re.sub(r"(e|es|ent)$", "", mot)
    return max(1, len(_VOYELLES.findall(mot)))


def kandel_moles(texte: str) -> float:
    """Indice de lisibilité de Kandel & Moles (1958) = 207 − 1,015 × mots/phrase − 73,6 × syllabes/mot."""
    phrases = max(1, len(re.findall(r"[.!?]+", texte)) or 1)
    mots = re.findall(r"[A-Za-zÀ-ÿœæ]+", texte)
    if not mots:
        return 0.0
    syllabes = sum(_syllabes(m) for m in mots)
    return 207 - 1.015 * len(mots) / phrases - 73.6 * syllabes / len(mots)


@cache
def _metric(name: str):
    return evaluate.load(name)


def evaluer(sources: list[str], predictions: list[str], references: list[str], bertscore: bool = True) -> dict:
    """Toutes les métriques sur un jeu de test. Une seule référence par phrase dans CLEAR."""
    refs = [[r] for r in references]
    scores = {
        "SARI": _metric("sari").compute(sources=sources, predictions=predictions, references=refs)["sari"],
        "BLEU": _metric("sacrebleu").compute(predictions=predictions, references=refs)["score"],
        "Kandel-Moles sortie": sum(map(kandel_moles, predictions)) / len(predictions),
        "Kandel-Moles source": sum(map(kandel_moles, sources)) / len(sources),
        "longueur sortie / source": sum(len(p.split()) for p in predictions) / sum(len(s.split()) for s in sources),
    }
    if bertscore:
        f1 = _metric("bertscore").compute(predictions=predictions, references=sources, lang="fr")["f1"]
        scores["BERTScore sens conservé"] = sum(f1) / len(f1)
    return scores


if __name__ == "__main__":
    facile = "Le chat dort. Il fait beau."
    dur = "L'administration concomitante d'anticoagulants oraux nécessite une surveillance hématologique rapprochée."
    assert kandel_moles(facile) > kandel_moles(dur), (kandel_moles(facile), kandel_moles(dur))
    src = ["la toxine botulique n'améliorait pas l'intensité de la douleur"]
    print(evaluer(src, ["la toxine ne réduisait pas la douleur"], ["la toxine botulique ne réduisait pas la douleur"],
                  bertscore=False))
