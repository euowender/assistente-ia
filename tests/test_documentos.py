from pathlib import Path

import pytest

from assistente_ia.documentos import (
    carregar_documento,
    carregar_pasta,
    dividir_em_trechos,
    ler_arquivo,
)

MD = """# Título

Introdução do documento.

## Primeira seção

Conteúdo da primeira seção com detalhes suficientes.

## Segunda seção

Conteúdo da segunda seção, também com detalhes.
"""


def test_dividir_respeita_secoes():
    trechos = dividir_em_trechos("doc.md", MD)
    secoes = {t.secao for t in trechos}
    assert "Primeira seção" in secoes
    assert "Segunda seção" in secoes


def test_dividir_ids_unicos_e_posicoes():
    trechos = dividir_em_trechos("doc.md", MD)
    ids = [t.id for t in trechos]
    assert len(ids) == len(set(ids))
    assert [t.posicao for t in trechos] == sorted(t.posicao for t in trechos)


def test_dividir_guarda_arquivo():
    trechos = dividir_em_trechos("manual.md", MD)
    assert all(t.arquivo == "manual.md" for t in trechos)


def test_dividir_texto_sem_cabecalho():
    trechos = dividir_em_trechos("nota.txt", "Um parágrafo simples de texto.")
    assert len(trechos) == 1
    assert trechos[0].secao == ""


def test_dividir_paragrafo_longo_respeita_limite():
    texto = "palavra " * 400
    trechos = dividir_em_trechos("longo.txt", texto, tamanho_max=200, sobreposicao=20)
    assert len(trechos) > 1
    assert all(len(t.texto) <= 200 + 20 + 10 for t in trechos)


def test_dividir_sobreposicao_repete_cauda():
    texto = ("Primeiro bloco com conteúdo. " * 10) + "\n\n" + ("Segundo bloco. " * 10)
    trechos = dividir_em_trechos("doc.txt", texto, tamanho_max=180, sobreposicao=40)
    assert len(trechos) >= 2
    cauda = trechos[0].texto[-40:]
    assert cauda.strip()[:10] in trechos[1].texto


def test_dividir_sobreposicao_zero():
    trechos = dividir_em_trechos("doc.txt", "Texto curto.", sobreposicao=0)
    assert len(trechos) == 1


def test_dividir_parametros_invalidos():
    with pytest.raises(ValueError):
        dividir_em_trechos("doc.txt", "x", tamanho_max=0)
    with pytest.raises(ValueError):
        dividir_em_trechos("doc.txt", "x", tamanho_max=100, sobreposicao=100)
    with pytest.raises(ValueError):
        dividir_em_trechos("doc.txt", "x", sobreposicao=-1)


def test_citacao_com_e_sem_secao():
    trechos = dividir_em_trechos("doc.md", MD)
    com_secao = next(t for t in trechos if t.secao)
    assert "doc.md" in com_secao.citacao()
    assert com_secao.secao in com_secao.citacao()


def test_ler_arquivo_txt(tmp_path: Path):
    arquivo = tmp_path / "nota.txt"
    arquivo.write_text("conteúdo da nota", encoding="utf-8")
    assert ler_arquivo(arquivo) == "conteúdo da nota"


def test_ler_arquivo_extensao_nao_suportada(tmp_path: Path):
    arquivo = tmp_path / "planilha.xlsx"
    arquivo.write_bytes(b"...")
    with pytest.raises(ValueError):
        ler_arquivo(arquivo)


def test_ler_pdf_sem_pypdf_erro_claro(tmp_path: Path):
    arquivo = tmp_path / "doc.pdf"
    arquivo.write_bytes(b"%PDF-1.4 falso")
    try:
        import pypdf  # noqa: F401

        pytest.skip("pypdf instalado neste ambiente")
    except ImportError:
        with pytest.raises(ValueError, match="pypdf"):
            ler_arquivo(arquivo)


def test_carregar_documento(tmp_path: Path):
    arquivo = tmp_path / "manual.md"
    arquivo.write_text(MD, encoding="utf-8")
    documento = carregar_documento(arquivo)
    assert documento.nome == "manual.md"
    assert documento.trechos


def test_carregar_pasta_ignora_outras_extensoes(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\n\nTexto A.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Texto B.", encoding="utf-8")
    (tmp_path / "c.png").write_bytes(b"...")
    documentos = carregar_pasta(tmp_path)
    assert [d.nome for d in documentos] == ["a.md", "b.txt"]


def test_carregar_pasta_inexistente(tmp_path: Path):
    with pytest.raises(ValueError):
        carregar_pasta(tmp_path / "nao-existe")
