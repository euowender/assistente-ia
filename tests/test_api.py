import json
import threading
import urllib.error
import urllib.request

import pytest

from assistente_ia.api import criar_servidor
from assistente_ia.rag import AssistenteRAG


@pytest.fixture()
def base_url(assistente_exemplo: AssistenteRAG):
    servidor = criar_servidor(assistente_exemplo, host="127.0.0.1", porta=0)
    porta = servidor.server_address[1]
    fio = threading.Thread(target=servidor.serve_forever, daemon=True)
    fio.start()
    yield f"http://127.0.0.1:{porta}"
    servidor.shutdown()
    servidor.server_close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=5) as resposta:
        return resposta.status, resposta.read().decode("utf-8")


def _post(url: str, corpo: dict):
    requisicao = urllib.request.Request(
        url,
        data=json.dumps(corpo).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(requisicao, timeout=5) as resposta:
            return resposta.status, json.loads(resposta.read().decode("utf-8"))
    except urllib.error.HTTPError as erro:
        return erro.code, json.loads(erro.read().decode("utf-8"))


def test_saude(base_url):
    status, corpo = _get(f"{base_url}/saude")
    dados = json.loads(corpo)
    assert status == 200
    assert dados["status"] == "ok"
    assert dados["documentos"] == 4
    assert dados["trechos"] > 0


def test_listar_documentos(base_url):
    status, corpo = _get(f"{base_url}/documentos")
    dados = json.loads(corpo)
    assert status == 200
    assert len(dados["documentos"]) == 4


def test_perguntar(base_url):
    status, dados = _post(
        f"{base_url}/perguntar", {"pergunta": "Como recupero um arquivo apagado?"}
    )
    assert status == 200
    assert dados["fontes"]
    assert dados["fontes"][0]["arquivo"] == "backup-e-recuperacao.md"
    assert dados["confianca"] > 0


def test_perguntar_sem_resultado(base_url):
    status, dados = _post(
        f"{base_url}/perguntar", {"pergunta": "Receita de bolo de cenoura?"}
    )
    assert status == 200
    assert dados["modo"] == "sem_resultado"
    assert dados["fontes"] == []


def test_perguntar_vazia_400(base_url):
    status, dados = _post(f"{base_url}/perguntar", {"pergunta": "  "})
    assert status == 400
    assert "erro" in dados


def test_indexar_documento(base_url):
    status, dados = _post(
        f"{base_url}/documentos",
        {"nome": "ferias.md", "texto": "# Férias\n\nSão 30 dias de férias por ano."},
    )
    assert status == 201
    assert dados["documentos"] == 5
    status, dados = _post(
        f"{base_url}/perguntar", {"pergunta": "Quantos dias de férias por ano?"}
    )
    assert dados["fontes"][0]["arquivo"] == "ferias.md"


def test_indexar_sem_campos_400(base_url):
    status, dados = _post(f"{base_url}/documentos", {"nome": "x.md"})
    assert status == 400


def test_json_invalido_400(base_url):
    requisicao = urllib.request.Request(
        f"{base_url}/perguntar",
        data=b"isto nao e json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(requisicao, timeout=5)
    assert exc.value.code == 400


def test_rota_desconhecida_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{base_url}/nao-existe")
    assert exc.value.code == 404


def test_pagina_web(base_url):
    status, corpo = _get(f"{base_url}/")
    assert status == 200
    assert "Assistente IA" in corpo
    assert "/perguntar" in corpo


def test_k_fora_do_intervalo_e_limitado(base_url):
    status, dados = _post(
        f"{base_url}/perguntar", {"pergunta": "senha rede", "k": 999}
    )
    assert status == 200
    assert len(dados["fontes"]) <= 10
