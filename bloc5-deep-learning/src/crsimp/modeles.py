"""Identifiants des modèles comparés et utilitaires partagés (tokenizers, format des prompts)."""

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

BARTHEZ = "moussaKam/barthez"   # encodeur-décodeur BART pré-entraîné en français, 139 M paramètres, Apache-2.0
QWEN = "Qwen/Qwen3-1.7B"        # décodeur seul multilingue, 1,7 Md paramètres, Apache-2.0
MAX_LENGTH = 128                # couvre > 99 % des phrases de CLEAR (voir notebook 01)

CONSIGNE = ("Réécris cette phrase médicale pour qu'un patient sans connaissances médicales la comprenne. "
            "Garde toutes les informations importantes (chiffres, médicaments, résultats).")


def tokenizer_barthez() -> PreTrainedTokenizerFast:
    """AutoTokenizer plante sur BARThez avec transformers 5 : on charge directement son tokenizer.json."""
    return PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(BARTHEZ, "tokenizer.json"),
        bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
        mask_token="<mask>", sep_token="</s>", cls_token="<s>",
    )


def messages(source: str, cible: str | None = None) -> list[dict]:
    """Conversation au format chat pour Qwen3 ; sans `cible`, c'est le prompt d'inférence."""
    msgs = [{"role": "user", "content": f"{CONSIGNE}\n\n{source}"}]
    if cible is not None:
        msgs.append({"role": "assistant", "content": cible})
    return msgs
