"""Provedores opcionais de embeddings e LLM (API compatível com OpenAI).

Nada aqui é obrigatório: sem as variáveis de ambiente, o sistema usa
TF-IDF local e respostas extrativas. Com as variáveis, usa os endpoints
configurados. As chamadas usam apenas urllib (biblioteca padrão).
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass


@dataclass
class ConfigProvedores:
    embeddings_url: str = ""
    embeddings_chave: str = ""
    embeddings_modelo: str = ""
    llm_url: str = ""
    llm_chave: str = ""
    llm_modelo: str = ""

    @classmethod
    def do_ambiente(cls) -> "ConfigProvedores":
        return cls(
            embeddings_url=os.environ.get("EMBEDDINGS_API_URL", ""),
            embeddings_chave=os.environ.get("EMBEDDINGS_API_KEY", ""),
            embeddings_modelo=os.environ.get("EMBEDDINGS_MODEL", ""),
            llm_url=os.environ.get("LLM_API_URL", ""),
            llm_chave=os.environ.get("LLM_API_KEY", ""),
            llm_modelo=os.environ.get("LLM_MODEL", ""),
        )

    @property
    def embeddings_ativo(self) -> bool:
        return bool(self.embeddings_url and self.embeddings_modelo)

    @property
    def llm_ativo(self) -> bool:
        return bool(self.llm_url and self.llm_modelo)


def _post_json(url: str, chave: str, corpo: dict, timeout: float = 30.0) -> dict:
    dados = json.dumps(corpo).encode("utf-8")
    requisicao = urllib.request.Request(
        url,
        data=dados,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {chave}"} if chave else {}),
        },
        method="POST",
    )
    with urllib.request.urlopen(requisicao, timeout=timeout) as resposta:
        return json.loads(resposta.read().decode("utf-8"))


def gerar_embeddings(config: ConfigProvedores, textos: list[str]) -> list[list[float]]:
    """Gera embeddings via endpoint compatível com OpenAI (/embeddings)."""
    if not config.embeddings_ativo:
        raise ValueError("Embeddings não configurados (EMBEDDINGS_API_URL/MODEL)")
    url = config.embeddings_url.rstrip("/") + "/embeddings"
    resposta = _post_json(
        url,
        config.embeddings_chave,
        {"model": config.embeddings_modelo, "input": textos},
    )
    itens = sorted(resposta["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in itens]


def cosseno_vetores(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    produto = sum(x * y for x, y in zip(a, b))
    norma_a = math.sqrt(sum(x * x for x in a))
    norma_b = math.sqrt(sum(y * y for y in b))
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return produto / (norma_a * norma_b)


def gerar_resposta_llm(
    config: ConfigProvedores, pergunta: str, contexto: str
) -> str:
    """Pede ao LLM uma resposta ancorada no contexto, com citações [n]."""
    if not config.llm_ativo:
        raise ValueError("LLM não configurado (LLM_API_URL/MODEL)")
    url = config.llm_url.rstrip("/") + "/chat/completions"
    sistema = (
        "Você responde perguntas usando SOMENTE o contexto fornecido. "
        "Cite as fontes no formato [1], [2] conforme a numeração do contexto. "
        "Se o contexto não responder à pergunta, diga claramente que não "
        "encontrou a informação nos documentos. Nunca invente fatos."
    )
    resposta = _post_json(
        url,
        config.llm_chave,
        {
            "model": config.llm_modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {
                    "role": "user",
                    "content": f"Contexto:\n{contexto}\n\nPergunta: {pergunta}",
                },
            ],
            "temperature": 0.2,
        },
    )
    return resposta["choices"][0]["message"]["content"].strip()
