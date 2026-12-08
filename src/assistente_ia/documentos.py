"""Carregamento e chunking de documentos (.md, .txt e .pdf opcional)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

EXTENSOES_SUPORTADAS = {".md", ".markdown", ".txt", ".pdf"}


@dataclass
class Trecho:
    """Um pedaço indexável de um documento, com metadados de origem."""

    id: str
    texto: str
    arquivo: str
    secao: str = ""
    posicao: int = 0

    def citacao(self) -> str:
        base = self.arquivo
        if self.secao:
            base += f" · seção “{self.secao}”"
        return base


@dataclass
class Documento:
    nome: str
    texto: str
    trechos: list[Trecho] = field(default_factory=list)


def ler_arquivo(caminho: Path) -> str:
    """Lê um arquivo suportado e devolve o texto puro."""
    extensao = caminho.suffix.lower()
    if extensao in {".md", ".markdown", ".txt"}:
        return caminho.read_text(encoding="utf-8", errors="replace")
    if extensao == ".pdf":
        return _ler_pdf(caminho)
    raise ValueError(f"Extensão não suportada: {extensao} ({caminho.name})")


def _ler_pdf(caminho: Path) -> str:
    try:
        from pypdf import PdfReader  # dependência opcional
    except ImportError as exc:
        raise ValueError(
            "Suporte a PDF requer a biblioteca opcional 'pypdf' "
            "(pip install pypdf). Arquivos .md e .txt funcionam sem ela."
        ) from exc
    leitor = PdfReader(str(caminho))
    paginas = [(pagina.extract_text() or "") for pagina in leitor.pages]
    return "\n\n".join(paginas)


_RE_CABECALHO = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _secoes_markdown(texto: str) -> list[tuple[str, str]]:
    """Divide markdown em (título da seção, corpo). Sem títulos → uma seção."""
    cabecalhos = list(_RE_CABECALHO.finditer(texto))
    if not cabecalhos:
        return [("", texto.strip())]
    secoes: list[tuple[str, str]] = []
    inicio = cabecalhos[0].start()
    if inicio > 0 and texto[:inicio].strip():
        secoes.append(("", texto[:inicio].strip()))
    for i, match in enumerate(cabecalhos):
        titulo = match.group(2).strip()
        fim = cabecalhos[i + 1].start() if i + 1 < len(cabecalhos) else len(texto)
        corpo = texto[match.end() : fim].strip()
        if corpo:
            secoes.append((titulo, corpo))
    return secoes


def _paragrafos(texto: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]


def _dividir_paragrafo_longo(paragrafo: str, tamanho_max: int) -> list[str]:
    """Quebra um parágrafo maior que o limite em partes por sentença/palavra."""
    if len(paragrafo) <= tamanho_max:
        return [paragrafo]
    partes: list[str] = []
    atual = ""
    for palavra in paragrafo.split():
        candidato = f"{atual} {palavra}".strip()
        if len(candidato) > tamanho_max and atual:
            partes.append(atual)
            atual = palavra
        else:
            atual = candidato
    if atual:
        partes.append(atual)
    return partes


def dividir_em_trechos(
    nome_arquivo: str,
    texto: str,
    tamanho_max: int = 600,
    sobreposicao: int = 120,
) -> list[Trecho]:
    """Chunking por seção/parágrafo com overlap configurável (em caracteres).

    Cada trecho guarda arquivo, seção e posição para permitir citações
    precisas. O overlap repete o fim do trecho anterior no início do
    próximo para não perder contexto nas fronteiras.
    """
    if tamanho_max <= 0:
        raise ValueError("tamanho_max deve ser positivo")
    if sobreposicao < 0 or sobreposicao >= tamanho_max:
        raise ValueError("sobreposicao deve ser >= 0 e menor que tamanho_max")

    trechos: list[Trecho] = []
    contador = 0
    for titulo, corpo in _secoes_markdown(texto):
        blocos: list[str] = []
        for paragrafo in _paragrafos(corpo):
            blocos.extend(_dividir_paragrafo_longo(paragrafo, tamanho_max))

        atual = ""
        for bloco in blocos:
            candidato = f"{atual}\n\n{bloco}".strip() if atual else bloco
            if len(candidato) <= tamanho_max:
                atual = candidato
                continue
            if atual:
                trechos.append(
                    Trecho(
                        id=f"{nome_arquivo}#{contador}",
                        texto=atual,
                        arquivo=nome_arquivo,
                        secao=titulo,
                        posicao=contador,
                    )
                )
                contador += 1
                cauda = atual[-sobreposicao:] if sobreposicao else ""
                atual = f"{cauda}\n\n{bloco}".strip() if cauda else bloco
            else:
                atual = bloco
        if atual:
            trechos.append(
                Trecho(
                    id=f"{nome_arquivo}#{contador}",
                    texto=atual,
                    arquivo=nome_arquivo,
                    secao=titulo,
                    posicao=contador,
                )
            )
            contador += 1
    return trechos


def carregar_documento(caminho: Path, **opcoes_chunking: int) -> Documento:
    texto = ler_arquivo(caminho)
    trechos = dividir_em_trechos(caminho.name, texto, **opcoes_chunking)
    return Documento(nome=caminho.name, texto=texto, trechos=trechos)


def carregar_pasta(pasta: Path, **opcoes_chunking: int) -> list[Documento]:
    """Carrega todos os documentos suportados de uma pasta (não recursivo)."""
    if not pasta.is_dir():
        raise ValueError(f"Pasta não encontrada: {pasta}")
    documentos: list[Documento] = []
    for caminho in sorted(pasta.iterdir()):
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_SUPORTADAS:
            documentos.append(carregar_documento(caminho, **opcoes_chunking))
    return documentos
