"""Pipeline RAG: indexação, busca e resposta com citações.

Sem LLM configurado, a resposta é extrativa: monta a resposta com as
sentenças mais relevantes dos trechos recuperados e cita as fontes.
Com LLM configurado, gera a resposta ancorada nos trechos recuperados.
Em ambos os casos, se nada relevante é encontrado, responde honestamente
que não encontrou — nunca inventa conteúdo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .documentos import Documento, Trecho, dividir_em_trechos
from .provedores import (
    ConfigProvedores,
    cosseno_vetores,
    gerar_embeddings,
    gerar_resposta_llm,
)
from .texto import dividir_sentencas, tokenizar
from .tfidf import IndiceTFIDF, ResultadoBusca

LIMIAR_RELEVANCIA = 0.08
MENSAGEM_SEM_RESULTADO = (
    "Não encontrei informações relevantes sobre isso nos documentos "
    "indexados. Tente reformular a pergunta ou indexar mais documentos."
)


@dataclass
class FonteCitada:
    arquivo: str
    secao: str
    trecho: str
    score: float


@dataclass
class Resposta:
    pergunta: str
    texto: str
    fontes: list[FonteCitada] = field(default_factory=list)
    confianca: float = 0.0  # score do melhor trecho, em [0, 1]
    modo: str = "extrativo"  # "extrativo" | "llm" | "sem_resultado"


class AssistenteRAG:
    """Assistente de perguntas e respostas sobre documentos."""

    def __init__(self, config: ConfigProvedores | None = None) -> None:
        self.config = config or ConfigProvedores.do_ambiente()
        self._indice = IndiceTFIDF()
        self._documentos: dict[str, Documento] = {}
        self._embeddings: dict[str, list[float]] = {}

    # -- indexação -----------------------------------------------------

    @property
    def total_documentos(self) -> int:
        return len(self._documentos)

    @property
    def total_trechos(self) -> int:
        return len(self._indice)

    def listar_documentos(self) -> list[dict[str, object]]:
        return [
            {"nome": doc.nome, "trechos": len(doc.trechos)}
            for doc in sorted(self._documentos.values(), key=lambda d: d.nome)
        ]

    def indexar_documentos(self, documentos: list[Documento]) -> int:
        """Indexa documentos (substituindo homônimos). Retorna nº de trechos."""
        for documento in documentos:
            self._documentos[documento.nome] = documento
        self._reconstruir_indice()
        return self.total_trechos

    def indexar_texto(self, nome: str, texto: str) -> int:
        trechos = dividir_em_trechos(nome, texto)
        return self.indexar_documentos(
            [Documento(nome=nome, texto=texto, trechos=trechos)]
        )

    def remover_documento(self, nome: str) -> bool:
        """Remove um documento do índice. Retorna False se ele não existe."""
        if nome not in self._documentos:
            return False
        del self._documentos[nome]
        self._reconstruir_indice()
        return True

    def _reconstruir_indice(self) -> None:
        trechos: list[Trecho] = []
        for documento in self._documentos.values():
            trechos.extend(documento.trechos)
        self._indice.indexar(trechos)
        self._embeddings = {}
        if self.config.embeddings_ativo and trechos:
            vetores = gerar_embeddings(self.config, [t.texto for t in trechos])
            self._embeddings = {t.id: v for t, v in zip(trechos, vetores)}

    # -- busca ---------------------------------------------------------

    def buscar(self, pergunta: str, k: int = 5) -> list[ResultadoBusca]:
        if self.config.embeddings_ativo and self._embeddings:
            return self._buscar_por_embeddings(pergunta, k)
        return self._indice.buscar(pergunta, k=k)

    def _buscar_por_embeddings(self, pergunta: str, k: int) -> list[ResultadoBusca]:
        vetor_pergunta = gerar_embeddings(self.config, [pergunta])[0]
        resultados: list[ResultadoBusca] = []
        for trecho in self._indice.trechos:
            vetor = self._embeddings.get(trecho.id)
            if vetor is None:
                continue
            score = cosseno_vetores(vetor_pergunta, vetor)
            if score > 0:
                resultados.append(ResultadoBusca(trecho=trecho, score=round(score, 6)))
        resultados.sort(key=lambda r: r.score, reverse=True)
        return resultados[:k]

    # -- resposta ------------------------------------------------------

    def perguntar(self, pergunta: str, k: int = 4) -> Resposta:
        pergunta = pergunta.strip()
        if not pergunta:
            raise ValueError("A pergunta não pode ser vazia")

        resultados = [
            r for r in self.buscar(pergunta, k=k) if r.score >= LIMIAR_RELEVANCIA
        ]
        if not resultados:
            return Resposta(
                pergunta=pergunta,
                texto=MENSAGEM_SEM_RESULTADO,
                fontes=[],
                confianca=0.0,
                modo="sem_resultado",
            )

        fontes = [
            FonteCitada(
                arquivo=r.trecho.arquivo,
                secao=r.trecho.secao,
                trecho=r.trecho.texto,
                score=r.score,
            )
            for r in resultados
        ]
        confianca = resultados[0].score

        if self.config.llm_ativo:
            contexto = "\n\n".join(
                f"[{i + 1}] ({r.trecho.citacao()})\n{r.trecho.texto}"
                for i, r in enumerate(resultados)
            )
            texto = gerar_resposta_llm(self.config, pergunta, contexto)
            return Resposta(
                pergunta=pergunta,
                texto=texto,
                fontes=fontes,
                confianca=confianca,
                modo="llm",
            )

        texto = self._resposta_extrativa(pergunta, resultados)
        return Resposta(
            pergunta=pergunta,
            texto=texto,
            fontes=fontes,
            confianca=confianca,
            modo="extrativo",
        )

    def _resposta_extrativa(
        self, pergunta: str, resultados: list[ResultadoBusca]
    ) -> str:
        """Monta a resposta com as sentenças mais relevantes, citando [n]."""
        termos_pergunta = set(tokenizar(pergunta))
        sentencas: list[tuple[float, int, str]] = []
        for indice_fonte, resultado in enumerate(resultados, start=1):
            for sentenca in dividir_sentencas(resultado.trecho.texto.replace("\n", " ")):
                termos = set(tokenizar(sentenca))
                if not termos:
                    continue
                cobertura = len(termos & termos_pergunta) / max(len(termos_pergunta), 1)
                sentencas.append((cobertura + resultado.score, indice_fonte, sentenca))

        sentencas.sort(key=lambda item: item[0], reverse=True)
        escolhidas: list[tuple[int, str]] = []
        vistas: set[str] = set()
        for _, fonte, sentenca in sentencas:
            chave = sentenca.lower()
            if chave in vistas:
                continue
            vistas.add(chave)
            escolhidas.append((fonte, sentenca))
            if len(escolhidas) >= 3:
                break

        if not escolhidas:
            primeiro = resultados[0]
            return f"{primeiro.trecho.texto.strip()} [1]"

        partes = [f"{sentenca} [{fonte}]" for fonte, sentenca in escolhidas]
        return " ".join(partes)
