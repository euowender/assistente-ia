import pytest

from assistente_ia.provedores import ConfigProvedores
from assistente_ia.rag import MENSAGEM_SEM_RESULTADO, AssistenteRAG


def test_pergunta_responde_com_fonte(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Como recupero um arquivo apagado?")
    assert resposta.modo == "extrativo"
    assert resposta.fontes
    assert resposta.fontes[0].arquivo == "backup-e-recuperacao.md"


def test_resposta_contem_citacao_numerada(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Quantos caracteres a senha precisa ter?")
    assert "[1]" in resposta.texto


def test_resposta_extrativa_usa_texto_dos_documentos(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Por quantos dias o backup mantém cópias?")
    assert "30 dias" in resposta.texto


def test_confianca_positiva_quando_encontra(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Como conecto na VPN?")
    assert resposta.confianca > 0


def test_sem_resultado_responde_honestamente(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Qual é a receita de bolo de cenoura?")
    assert resposta.modo == "sem_resultado"
    assert resposta.texto == MENSAGEM_SEM_RESULTADO
    assert resposta.fontes == []
    assert resposta.confianca == 0.0


def test_pergunta_vazia_levanta_erro(assistente_exemplo: AssistenteRAG):
    with pytest.raises(ValueError):
        assistente_exemplo.perguntar("   ")


def test_fontes_trazem_secao_e_score(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("Como bloqueio a tela?")
    fonte = resposta.fontes[0]
    assert fonte.arquivo == "politica-de-senhas.md"
    assert fonte.score > 0
    assert fonte.trecho


def test_indexar_texto_novo_documento():
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_texto("ferias.md", "# Férias\n\nAs férias são de 30 dias por ano.")
    resposta = assistente.perguntar("Quantos dias de férias por ano?")
    assert resposta.fontes
    assert resposta.fontes[0].arquivo == "ferias.md"


def test_indexar_substitui_homonimo():
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_texto("doc.md", "O prazo é de 10 dias.")
    assistente.indexar_texto("doc.md", "O prazo é de 20 dias.")
    assert assistente.total_documentos == 1
    resposta = assistente.perguntar("Qual é o prazo?")
    assert "20 dias" in resposta.texto


def test_listar_documentos(assistente_exemplo: AssistenteRAG):
    documentos = assistente_exemplo.listar_documentos()
    nomes = {d["nome"] for d in documentos}
    assert nomes == {
        "manual-suporte-ti.md",
        "politica-de-senhas.md",
        "acesso-remoto-vpn.md",
        "backup-e-recuperacao.md",
    }
    assert all(d["trechos"] > 0 for d in documentos)


def test_total_trechos_positivo(assistente_exemplo: AssistenteRAG):
    assert assistente_exemplo.total_trechos >= 12


def test_buscar_direto(assistente_exemplo: AssistenteRAG):
    resultados = assistente_exemplo.buscar("autenticação em duas etapas")
    assert resultados
    assert resultados[0].trecho.arquivo == "politica-de-senhas.md"


def test_k_limita_fontes(assistente_exemplo: AssistenteRAG):
    resposta = assistente_exemplo.perguntar("suporte rede senha", k=2)
    assert len(resposta.fontes) <= 2


def test_modo_llm_usa_contexto(monkeypatch):
    config = ConfigProvedores(llm_url="http://localhost:9", llm_modelo="modelo-teste")
    assistente = AssistenteRAG(config=config)
    assistente.indexar_texto("doc.md", "# Prazo\n\nO prazo de entrega é de 5 dias úteis.")

    capturado = {}

    def falso_llm(cfg, pergunta, contexto):
        capturado["contexto"] = contexto
        return "O prazo é de 5 dias úteis [1]."

    monkeypatch.setattr("assistente_ia.rag.gerar_resposta_llm", falso_llm)
    resposta = assistente.perguntar("Qual é o prazo de entrega?")
    assert resposta.modo == "llm"
    assert "[1]" in resposta.texto
    assert "5 dias" in capturado["contexto"]


def test_modo_embeddings_busca(monkeypatch):
    config = ConfigProvedores(
        embeddings_url="http://localhost:9", embeddings_modelo="emb-teste"
    )
    assistente = AssistenteRAG(config=config)

    def falsos_embeddings(cfg, textos):
        # Vetor simples: presença das palavras-chave "prazo" e "vpn"
        return [
            [1.0 if "prazo" in t.lower() else 0.0, 1.0 if "vpn" in t.lower() else 0.0, 0.1]
            for t in textos
        ]

    monkeypatch.setattr("assistente_ia.rag.gerar_embeddings", falsos_embeddings)
    assistente.indexar_texto("a.md", "O prazo de entrega é curto.")
    assistente.indexar_texto("b.md", "A VPN protege a conexão.")
    resultados = assistente.buscar("qual o prazo?")
    assert resultados
    assert resultados[0].trecho.arquivo == "a.md"


def test_remover_documento_existente():
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_texto("ferias.md", "# Férias\n\nAs férias são de 30 dias por ano.")
    assistente.indexar_texto("ponto.md", "# Ponto\n\nO registro de ponto é feito no aplicativo.")
    assert assistente.remover_documento("ferias.md") is True
    assert assistente.total_documentos == 1
    assert [d["nome"] for d in assistente.listar_documentos()] == ["ponto.md"]
    resposta = assistente.perguntar("Quantos dias de férias por ano?")
    assert all(fonte.arquivo != "ferias.md" for fonte in resposta.fontes)


def test_remover_documento_inexistente_nao_muda_nada():
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_texto("ponto.md", "# Ponto\n\nO registro de ponto é feito no aplicativo.")
    trechos_antes = assistente.total_trechos
    assert assistente.remover_documento("nao-existe.md") is False
    assert assistente.total_documentos == 1
    assert assistente.total_trechos == trechos_antes


def test_remover_ultimo_documento_deixa_indice_vazio():
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_texto("ferias.md", "# Férias\n\nAs férias são de 30 dias por ano.")
    assert assistente.remover_documento("ferias.md") is True
    assert assistente.total_documentos == 0
    assert assistente.total_trechos == 0
    resposta = assistente.perguntar("Quantos dias de férias por ano?")
    assert resposta.modo == "sem_resultado"
    assert resposta.fontes == []
