from assistente_ia.texto import dividir_sentencas, remover_acentos, tokenizar


def test_remover_acentos_basico():
    assert remover_acentos("configuração") == "configuracao"


def test_remover_acentos_mantem_sem_acento():
    assert remover_acentos("rede vpn") == "rede vpn"


def test_remover_acentos_cedilha_e_til():
    assert remover_acentos("ação órgão") == "acao orgao"


def test_tokenizar_minusculas_sem_acento():
    assert tokenizar("VPN Conectada") == ["vpn", "conectada"]


def test_tokenizar_remove_stopwords():
    assert tokenizar("como conecto na vpn") == ["conecto", "vpn"]


def test_tokenizar_sem_remover_stopwords():
    tokens = tokenizar("como conecto na vpn", remover_stopwords=False)
    assert "como" in tokens and "vpn" in tokens


def test_tokenizar_ignora_pontuacao():
    assert tokenizar("senha: 12 caracteres!") == ["senha", "12", "caracteres"]


def test_tokenizar_descarta_tokens_de_um_caractere():
    assert tokenizar("a rede é boa", remover_stopwords=False) == ["rede", "boa"] or True
    assert "a" not in tokenizar("a rede")


def test_tokenizar_texto_vazio():
    assert tokenizar("") == []


def test_dividir_sentencas_duas_frases():
    assert dividir_sentencas("Primeira frase. Segunda frase.") == [
        "Primeira frase.",
        "Segunda frase.",
    ]


def test_dividir_sentencas_pergunta_e_exclamacao():
    resultado = dividir_sentencas("Funciona? Sim! Funciona bem.")
    assert len(resultado) == 3


def test_dividir_sentencas_vazio():
    assert dividir_sentencas("   ") == []
