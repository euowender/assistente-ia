from assistente_ia.documentos import Trecho
from assistente_ia.tfidf import IndiceTFIDF


def _trechos() -> list[Trecho]:
    return [
        Trecho(id="a#0", texto="A senha de rede expira a cada 90 dias.", arquivo="senhas.md"),
        Trecho(id="b#0", texto="A VPN conecta o notebook à rede da empresa.", arquivo="vpn.md"),
        Trecho(id="c#0", texto="O backup copia os arquivos todas as noites.", arquivo="backup.md"),
    ]


def test_busca_encontra_trecho_relevante():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    resultados = indice.buscar("quando a senha expira?")
    assert resultados
    assert resultados[0].trecho.arquivo == "senhas.md"


def test_busca_score_entre_zero_e_um():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    for resultado in indice.buscar("backup de arquivos"):
        assert 0 < resultado.score <= 1


def test_busca_ordena_por_score():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    scores = [r.score for r in indice.buscar("rede senha vpn backup", k=3)]
    assert scores == sorted(scores, reverse=True)


def test_busca_respeita_k():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    assert len(indice.buscar("rede", k=1)) == 1


def test_busca_k_zero_ou_negativo():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    assert indice.buscar("rede", k=0) == []
    assert indice.buscar("rede", k=-2) == []


def test_busca_indice_vazio():
    assert IndiceTFIDF().buscar("qualquer coisa") == []


def test_busca_sem_termos_relevantes():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    assert indice.buscar("receita de bolo de cenoura") == []


def test_busca_ignora_acentos_e_caixa():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    resultados = indice.buscar("SENHA EXPIRA")
    assert resultados and resultados[0].trecho.arquivo == "senhas.md"


def test_len_do_indice():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    assert len(indice) == 3


def test_reindexar_substitui():
    indice = IndiceTFIDF()
    indice.indexar(_trechos())
    indice.indexar(_trechos()[:1])
    assert len(indice) == 1


def test_termo_raro_pesa_mais():
    trechos = _trechos() + [
        Trecho(id="d#0", texto="A rede da empresa usa VPN e senha forte.", arquivo="rede.md")
    ]
    indice = IndiceTFIDF()
    indice.indexar(trechos)
    resultados = indice.buscar("backup")
    assert resultados[0].trecho.arquivo == "backup.md"
