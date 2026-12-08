"""CLI do Assistente IA: indexar, perguntar, avaliar e servir."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import servir
from .avaliacao import avaliar, carregar_casos
from .documentos import carregar_pasta
from .rag import AssistenteRAG

RAIZ = Path(__file__).resolve().parents[2]


def _resolver(caminho_relativo: str) -> Path:
    """Localiza um recurso do projeto (rodando do repo ou instalado)."""
    candidatos = [RAIZ / caminho_relativo, Path.cwd() / caminho_relativo]
    for candidato in candidatos:
        if candidato.exists():
            return candidato
    return candidatos[0]


PASTA_EXEMPLO = _resolver("docs_exemplo")
ARQUIVO_AVALIACAO = _resolver("avaliacao/perguntas.json")


def _assistente_com_pasta(pasta: Path) -> AssistenteRAG:
    assistente = AssistenteRAG()
    documentos = carregar_pasta(pasta)
    assistente.indexar_documentos(documentos)
    return assistente


def _imprimir_resposta(resposta: object) -> None:
    print(resposta.texto)  # type: ignore[attr-defined]
    print()
    print(f"Confiança: {resposta.confianca:.2f} · modo: {resposta.modo}")  # type: ignore[attr-defined]
    if resposta.fontes:  # type: ignore[attr-defined]
        print("Fontes:")
        for i, fonte in enumerate(resposta.fontes, start=1):  # type: ignore[attr-defined]
            secao = f" · seção “{fonte.secao}”" if fonte.secao else ""
            print(f"  [{i}] {fonte.arquivo}{secao} (score {fonte.score:.3f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="assistente-ia",
        description="Assistente de IA com RAG sobre documentos (pt-BR).",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    p_indexar = sub.add_parser("indexar", help="Indexa documentos de uma pasta")
    p_indexar.add_argument("--pasta", default=str(PASTA_EXEMPLO))

    p_perguntar = sub.add_parser("perguntar", help="Faz uma pergunta aos documentos")
    p_perguntar.add_argument("pergunta")
    p_perguntar.add_argument("--pasta", default=str(PASTA_EXEMPLO))
    p_perguntar.add_argument("--k", type=int, default=4)
    p_perguntar.add_argument("--json", action="store_true", help="Saída em JSON")

    p_avaliar = sub.add_parser("avaliar", help="Roda a avaliação de qualidade")
    p_avaliar.add_argument("--pasta", default=str(PASTA_EXEMPLO))
    p_avaliar.add_argument("--casos", default=str(ARQUIVO_AVALIACAO))
    p_avaliar.add_argument("--k", type=int, default=3)

    p_servir = sub.add_parser("servir", help="Sobe a API HTTP e a interface web")
    p_servir.add_argument("--pasta", default=str(PASTA_EXEMPLO))
    p_servir.add_argument("--host", default="127.0.0.1")
    p_servir.add_argument("--porta", type=int, default=8000)

    args = parser.parse_args(argv)

    try:
        if args.comando == "indexar":
            assistente = _assistente_com_pasta(Path(args.pasta))
            print(
                f"Indexados {assistente.total_documentos} documento(s), "
                f"{assistente.total_trechos} trecho(s)."
            )
            for documento in assistente.listar_documentos():
                print(f"  - {documento['nome']} ({documento['trechos']} trechos)")
            return 0

        if args.comando == "perguntar":
            assistente = _assistente_com_pasta(Path(args.pasta))
            resposta = assistente.perguntar(args.pergunta, k=args.k)
            if args.json:
                print(
                    json.dumps(
                        {
                            "resposta": resposta.texto,
                            "confianca": resposta.confianca,
                            "modo": resposta.modo,
                            "fontes": [
                                {
                                    "arquivo": f.arquivo,
                                    "secao": f.secao,
                                    "score": f.score,
                                }
                                for f in resposta.fontes
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                _imprimir_resposta(resposta)
            return 0

        if args.comando == "avaliar":
            assistente = _assistente_com_pasta(Path(args.pasta))
            casos = carregar_casos(Path(args.casos))
            resultado = avaliar(assistente, casos, k=args.k)
            print(resultado.resumo())
            for detalhe in resultado.detalhes:
                marca = "OK " if detalhe["acerto_topk"] else "FALHA"
                print(
                    f"  [{marca}] {detalhe['pergunta']} "
                    f"→ esperado {detalhe['fonte_esperada']}, "
                    f"recuperado {detalhe['fontes_recuperadas']}"
                )
            return 0

        if args.comando == "servir":
            assistente = _assistente_com_pasta(Path(args.pasta))
            print(
                f"Base carregada: {assistente.total_documentos} documento(s), "
                f"{assistente.total_trechos} trecho(s)."
            )
            servir(assistente, host=args.host, porta=args.porta)
            return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
