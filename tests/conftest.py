import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from assistente_ia.documentos import carregar_pasta
from assistente_ia.provedores import ConfigProvedores
from assistente_ia.rag import AssistenteRAG

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture()
def assistente_exemplo() -> AssistenteRAG:
    assistente = AssistenteRAG(config=ConfigProvedores())
    assistente.indexar_documentos(carregar_pasta(RAIZ / "docs_exemplo"))
    return assistente
