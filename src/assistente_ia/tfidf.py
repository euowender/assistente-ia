"""Índice TF-IDF com similaridade de cosseno em Python puro (sem numpy).

Implementação deliberadamente simples e auditável: vetores esparsos como
dicionários termo → peso. Para bases de demonstração e estudo é mais que
suficiente; o README documenta os limites dessa escolha.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .documentos import Trecho
from .texto import tokenizar


@dataclass
class ResultadoBusca:
    trecho: Trecho
    score: float  # similaridade de cosseno em [0, 1]


class IndiceTFIDF:
    """Índice invertido TF-IDF sobre uma lista de trechos."""

    def __init__(self) -> None:
        self._trechos: list[Trecho] = []
        self._vetores: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._normas: list[float] = []

    def __len__(self) -> int:
        return len(self._trechos)

    @property
    def trechos(self) -> list[Trecho]:
        return list(self._trechos)

    def indexar(self, trechos: list[Trecho]) -> None:
        """(Re)constrói o índice a partir dos trechos informados."""
        self._trechos = list(trechos)
        documentos_tokens = [tokenizar(t.texto) for t in self._trechos]
        total = len(documentos_tokens)

        frequencia_documento: Counter[str] = Counter()
        for tokens in documentos_tokens:
            frequencia_documento.update(set(tokens))

        self._idf = {
            termo: math.log((1 + total) / (1 + df)) + 1.0
            for termo, df in frequencia_documento.items()
        }

        self._vetores = []
        self._normas = []
        for tokens in documentos_tokens:
            vetor = self._vetorizar_tokens(tokens)
            self._vetores.append(vetor)
            self._normas.append(math.sqrt(sum(v * v for v in vetor.values())))

    def _vetorizar_tokens(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        contagem = Counter(tokens)
        vetor: dict[str, float] = {}
        for termo, qtd in contagem.items():
            idf = self._idf.get(termo)
            if idf is None:
                continue
            tf = 1.0 + math.log(qtd)  # TF sublinear
            vetor[termo] = tf * idf
        return vetor

    def buscar(self, consulta: str, k: int = 5) -> list[ResultadoBusca]:
        """Busca os k trechos mais similares à consulta (cosseno)."""
        if k <= 0 or not self._trechos:
            return []
        vetor_consulta = self._vetorizar_tokens(tokenizar(consulta))
        if not vetor_consulta:
            return []
        norma_consulta = math.sqrt(sum(v * v for v in vetor_consulta.values()))
        if norma_consulta == 0:
            return []

        resultados: list[ResultadoBusca] = []
        for trecho, vetor, norma in zip(self._trechos, self._vetores, self._normas):
            if norma == 0:
                continue
            produto = sum(
                peso * vetor.get(termo, 0.0) for termo, peso in vetor_consulta.items()
            )
            if produto <= 0:
                continue
            score = produto / (norma_consulta * norma)
            resultados.append(ResultadoBusca(trecho=trecho, score=round(score, 6)))

        resultados.sort(key=lambda r: r.score, reverse=True)
        return resultados[:k]
