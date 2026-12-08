from pathlib import Path

from assistente_ia.avaliacao import CasoAvaliacao, avaliar, carregar_casos
from assistente_ia.rag import AssistenteRAG

RAIZ = Path(__file__).resolve().parents[1]


def test_carregar_casos():
    casos = carregar_casos(RAIZ / "avaliacao" / "perguntas.json")
    assert len(casos) == 14
    assert all(caso.pergunta and caso.fonte_esperada for caso in casos)


def test_avaliacao_base_exemplo(assistente_exemplo: AssistenteRAG):
    casos = carregar_casos(RAIZ / "avaliacao" / "perguntas.json")
    resultado = avaliar(assistente_exemplo, casos, k=3)
    assert resultado.total == 14
    assert resultado.precisao_topk >= 0.85
    assert resultado.precisao_top1 >= 0.7


def test_avaliacao_detalhes(assistente_exemplo: AssistenteRAG):
    casos = [
        CasoAvaliacao(
            pergunta="Como recupero um arquivo apagado?",
            fonte_esperada="backup-e-recuperacao.md",
        )
    ]
    resultado = avaliar(assistente_exemplo, casos, k=3)
    assert resultado.acertos_top1 == 1
    assert resultado.detalhes[0]["fontes_recuperadas"][0] == "backup-e-recuperacao.md"


def test_avaliacao_resumo_texto(assistente_exemplo: AssistenteRAG):
    casos = carregar_casos(RAIZ / "avaliacao" / "perguntas.json")
    resultado = avaliar(assistente_exemplo, casos, k=3)
    resumo = resultado.resumo()
    assert "14 perguntas" in resumo
    assert "%" in resumo


def test_avaliacao_sem_casos(assistente_exemplo: AssistenteRAG):
    resultado = avaliar(assistente_exemplo, [], k=3)
    assert resultado.total == 0
    assert resultado.precisao_top1 == 0.0
