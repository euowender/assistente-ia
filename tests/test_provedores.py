import pytest

from assistente_ia.provedores import (
    ConfigProvedores,
    cosseno_vetores,
    gerar_embeddings,
    gerar_resposta_llm,
)


def test_config_padrao_inativa():
    config = ConfigProvedores()
    assert not config.embeddings_ativo
    assert not config.llm_ativo


def test_config_do_ambiente(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "https://api.exemplo.com/v1")
    monkeypatch.setenv("LLM_MODEL", "modelo-x")
    monkeypatch.setenv("EMBEDDINGS_API_URL", "https://api.exemplo.com/v1")
    monkeypatch.setenv("EMBEDDINGS_MODEL", "emb-x")
    config = ConfigProvedores.do_ambiente()
    assert config.llm_ativo
    assert config.embeddings_ativo


def test_config_parcial_inativa():
    config = ConfigProvedores(llm_url="https://api.exemplo.com/v1")
    assert not config.llm_ativo


def test_cosseno_vetores_identicos():
    assert cosseno_vetores([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)


def test_cosseno_vetores_ortogonais():
    assert cosseno_vetores([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosseno_vetores_tamanhos_diferentes():
    assert cosseno_vetores([1.0], [1.0, 2.0]) == 0.0


def test_cosseno_vetor_zero():
    assert cosseno_vetores([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_embeddings_sem_config_erro():
    with pytest.raises(ValueError):
        gerar_embeddings(ConfigProvedores(), ["texto"])


def test_llm_sem_config_erro():
    with pytest.raises(ValueError):
        gerar_resposta_llm(ConfigProvedores(), "pergunta", "contexto")


def test_embeddings_chama_endpoint(monkeypatch):
    config = ConfigProvedores(
        embeddings_url="https://api.exemplo.com/v1", embeddings_modelo="emb"
    )

    def falso_post(url, chave, corpo, timeout=30.0):
        assert url.endswith("/embeddings")
        assert corpo["model"] == "emb"
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }

    monkeypatch.setattr("assistente_ia.provedores._post_json", falso_post)
    vetores = gerar_embeddings(config, ["a", "b"])
    assert vetores == [[1.0, 0.0], [0.0, 1.0]]


def test_llm_chama_endpoint(monkeypatch):
    config = ConfigProvedores(llm_url="https://api.exemplo.com/v1", llm_modelo="m")

    def falso_post(url, chave, corpo, timeout=30.0):
        assert url.endswith("/chat/completions")
        mensagens = corpo["messages"]
        assert "SOMENTE o contexto" in mensagens[0]["content"]
        return {"choices": [{"message": {"content": "Resposta [1]."}}]}

    monkeypatch.setattr("assistente_ia.provedores._post_json", falso_post)
    assert gerar_resposta_llm(config, "pergunta?", "contexto") == "Resposta [1]."
