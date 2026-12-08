import json

from assistente_ia.cli import main


def test_cli_indexar(capsys):
    codigo = main(["indexar"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "4 documento(s)" in saida


def test_cli_perguntar(capsys):
    codigo = main(["perguntar", "Como recupero um arquivo apagado?"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "backup-e-recuperacao.md" in saida
    assert "Confiança:" in saida


def test_cli_perguntar_json(capsys):
    codigo = main(["perguntar", "Como conecto na VPN?", "--json"])
    dados = json.loads(capsys.readouterr().out)
    assert codigo == 0
    assert dados["fontes"][0]["arquivo"] == "acesso-remoto-vpn.md"


def test_cli_avaliar(capsys):
    codigo = main(["avaliar"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "14 perguntas" in saida


def test_cli_pasta_inexistente(capsys):
    codigo = main(["indexar", "--pasta", "/pasta/que/nao/existe"])
    assert codigo == 1
    assert "Erro:" in capsys.readouterr().err
