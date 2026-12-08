"""Utilidades de texto: normalização, tokenização e stopwords em pt-BR."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS_PT: frozenset[str] = frozenset(
    """
    a o e de do da dos das em no na nos nas por pelo pela pelos pelas para com sem
    que se como mais mas ao aos à às um uma uns umas é são foi ser está estão eu
    você ele ela nós eles elas meu minha seu sua seus suas isso isto esse essa
    este esta esses essas estes estas aquele aquela onde quando qual quais quem
    já também muito pouco sobre entre até após antes durante ou nem não sim
    lhe lhes me te nos vos há era eram tem têm tinha pode podem deve devem
    """.split()
)

_RE_TOKEN = re.compile(r"[a-z0-9]+")


def remover_acentos(texto: str) -> str:
    """Remove acentos mantendo as letras base (ç → c, ã → a etc.)."""
    normalizado = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in normalizado if not unicodedata.combining(c))


def tokenizar(texto: str, remover_stopwords: bool = True) -> list[str]:
    """Tokeniza em minúsculas sem acento; opcionalmente remove stopwords."""
    tokens = _RE_TOKEN.findall(remover_acentos(texto.lower()))
    if remover_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS_PT and len(t) > 1]
    return tokens


def dividir_sentencas(texto: str) -> list[str]:
    """Divide um texto em sentenças de forma simples e previsível."""
    partes = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ú0-9\"“])", texto.strip())
    return [p.strip() for p in partes if p.strip()]
