"""Avaliação de qualidade da recuperação (precisão@k e acerto de fonte)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .rag import AssistenteRAG


@dataclass
class CasoAvaliacao:
    pergunta: str
    fonte_esperada: str  # nome do arquivo que deveria ser recuperado


@dataclass
class ResultadoAvaliacao:
    total: int
    acertos_top1: int
    acertos_topk: int
    k: int
    detalhes: list[dict[str, object]]

    @property
    def precisao_top1(self) -> float:
        return self.acertos_top1 / self.total if self.total else 0.0

    @property
    def precisao_topk(self) -> float:
        return self.acertos_topk / self.total if self.total else 0.0

    def resumo(self) -> str:
        return (
            f"Avaliação com {self.total} perguntas: "
            f"fonte correta em 1º lugar em {self.acertos_top1} "
            f"({self.precisao_top1:.0%}); fonte correta entre os "
            f"{self.k} primeiros em {self.acertos_topk} ({self.precisao_topk:.0%})."
        )


def carregar_casos(caminho: Path) -> list[CasoAvaliacao]:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return [
        CasoAvaliacao(pergunta=item["pergunta"], fonte_esperada=item["fonte_esperada"])
        for item in dados
    ]


def avaliar(
    assistente: AssistenteRAG, casos: list[CasoAvaliacao], k: int = 3
) -> ResultadoAvaliacao:
    acertos_top1 = 0
    acertos_topk = 0
    detalhes: list[dict[str, object]] = []
    for caso in casos:
        resultados = assistente.buscar(caso.pergunta, k=k)
        fontes = [r.trecho.arquivo for r in resultados]
        top1 = bool(fontes) and fontes[0] == caso.fonte_esperada
        topk = caso.fonte_esperada in fontes
        acertos_top1 += int(top1)
        acertos_topk += int(topk)
        detalhes.append(
            {
                "pergunta": caso.pergunta,
                "fonte_esperada": caso.fonte_esperada,
                "fontes_recuperadas": fontes,
                "acerto_top1": top1,
                "acerto_topk": topk,
            }
        )
    return ResultadoAvaliacao(
        total=len(casos),
        acertos_top1=acertos_top1,
        acertos_topk=acertos_topk,
        k=k,
        detalhes=detalhes,
    )
