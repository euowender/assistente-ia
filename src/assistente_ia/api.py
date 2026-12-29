"""API HTTP com http.server (biblioteca padrão) + interface web estática.

Endpoints:
  GET  /saude       → estado do serviço e contadores
  GET  /documentos  → lista documentos indexados
  POST /documentos  → ingere {"nome": "...", "texto": "..."}
  DELETE /documentos/<nome> → remove o documento do índice
  POST /perguntar   → {"pergunta": "...", "k": 4} → resposta com citações
  GET  /            → interface web (web/index.html)
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .rag import AssistenteRAG

RAIZ = Path(__file__).resolve().parents[2]


def _pagina_web() -> Path:
    for candidato in (RAIZ / "web" / "index.html", Path.cwd() / "web" / "index.html"):
        if candidato.is_file():
            return candidato
    return RAIZ / "web" / "index.html"


PAGINA_WEB = _pagina_web()
LIMITE_CORPO_BYTES = 2_000_000


class _ErroHttp(Exception):
    """Erro de requisição com status HTTP próprio (400, 413 etc.)."""

    def __init__(self, status: int, mensagem: str) -> None:
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem


def _resposta_para_json(resposta: Any) -> dict[str, Any]:
    return {
        "pergunta": resposta.pergunta,
        "resposta": resposta.texto,
        "confianca": resposta.confianca,
        "modo": resposta.modo,
        "fontes": [
            {
                "arquivo": fonte.arquivo,
                "secao": fonte.secao,
                "trecho": fonte.trecho,
                "score": fonte.score,
            }
            for fonte in resposta.fontes
        ],
    }


def criar_servidor(
    assistente: AssistenteRAG, host: str = "127.0.0.1", porta: int = 8000
) -> ThreadingHTTPServer:
    class Manipulador(BaseHTTPRequestHandler):
        server_version = "AssistenteIA/1.0"

        # -- utilidades ------------------------------------------------
        def _enviar_json(self, status: int, corpo: dict[str, Any]) -> None:
            dados = json.dumps(corpo, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(dados)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(dados)

        @property
        def _rota(self) -> str:
            # A query string não faz parte da rota (/saude?origem=x).
            return urlparse(self.path).path

        def _ler_json(self) -> dict[str, Any]:
            bruto = self.headers.get("Content-Length")
            try:
                tamanho = int(bruto) if bruto is not None else 0
            except ValueError:
                raise _ErroHttp(400, "Content-Length inválido") from None
            if tamanho < 0:
                raise _ErroHttp(400, "Content-Length inválido")
            if tamanho > LIMITE_CORPO_BYTES:
                raise _ErroHttp(413, "Corpo da requisição acima do limite")
            if tamanho == 0:
                raise _ErroHttp(400, "Corpo JSON inválido ou ausente")
            try:
                corpo = json.loads(self.rfile.read(tamanho).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise _ErroHttp(400, "Corpo JSON inválido ou ausente") from None
            if not isinstance(corpo, dict):
                raise _ErroHttp(400, "O corpo deve ser um objeto JSON")
            return corpo

        def log_message(self, *args: object) -> None:  # silencia logs
            pass

        # -- rotas -----------------------------------------------------
        def do_GET(self) -> None:
            if self._rota == "/saude":
                self._enviar_json(
                    200,
                    {
                        "status": "ok",
                        "documentos": assistente.total_documentos,
                        "trechos": assistente.total_trechos,
                        "llm_ativo": assistente.config.llm_ativo,
                        "embeddings_ativo": assistente.config.embeddings_ativo,
                    },
                )
            elif self._rota == "/documentos":
                self._enviar_json(200, {"documentos": assistente.listar_documentos()})
            elif self._rota in ("/", "/index.html"):
                self._servir_pagina()
            else:
                self._enviar_json(404, {"erro": "Rota não encontrada"})

        def _servir_pagina(self) -> None:
            if not PAGINA_WEB.is_file():
                self._enviar_json(404, {"erro": "Interface web não encontrada"})
                return
            dados = PAGINA_WEB.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(dados)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(dados)

        def do_POST(self) -> None:
            try:
                corpo = self._ler_json()
            except _ErroHttp as erro:
                self._enviar_json(erro.status, {"erro": erro.mensagem})
                return
            if self._rota == "/documentos":
                nome_bruto = corpo.get("nome", "")
                texto = corpo.get("texto", "")
                if not isinstance(nome_bruto, str) or not isinstance(texto, str):
                    self._enviar_json(
                        400, {"erro": "Campos 'nome' e 'texto' devem ser textos"}
                    )
                    return
                nome = nome_bruto.strip()
                if not nome or not texto.strip():
                    self._enviar_json(
                        400, {"erro": "Campos 'nome' e 'texto' são obrigatórios"}
                    )
                    return
                total = assistente.indexar_texto(nome, texto)
                self._enviar_json(
                    201,
                    {
                        "documento": nome,
                        "trechos_indexados": total,
                        "documentos": assistente.total_documentos,
                    },
                )
            elif self._rota == "/perguntar":
                pergunta = corpo.get("pergunta", "")
                if not isinstance(pergunta, str):
                    self._enviar_json(400, {"erro": "Campo 'pergunta' deve ser texto"})
                    return
                k = corpo.get("k", 4)
                if isinstance(k, bool) or not isinstance(k, int):
                    self._enviar_json(400, {"erro": "Campo 'k' deve ser um inteiro"})
                    return
                k = max(1, min(k, 10))
                try:
                    resposta = assistente.perguntar(pergunta, k=k)
                except ValueError as exc:
                    self._enviar_json(400, {"erro": str(exc)})
                    return
                self._enviar_json(200, _resposta_para_json(resposta))
            else:
                self._enviar_json(404, {"erro": "Rota não encontrada"})

        def do_DELETE(self) -> None:
            prefixo = "/documentos/"
            if not self._rota.startswith(prefixo):
                self._enviar_json(404, {"erro": "Rota não encontrada"})
                return
            # O nome pode vir codificado na URL (espaços, acentos etc.).
            nome = unquote(self._rota[len(prefixo) :]).strip()
            if not nome or not assistente.remover_documento(nome):
                self._enviar_json(404, {"erro": "Documento não encontrado"})
                return
            self._enviar_json(
                200,
                {
                    "documento": nome,
                    "documentos": assistente.total_documentos,
                    "trechos_indexados": assistente.total_trechos,
                },
            )

    return ThreadingHTTPServer((host, porta), Manipulador)


def servir(assistente: AssistenteRAG, host: str = "127.0.0.1", porta: int = 8000) -> None:
    servidor = criar_servidor(assistente, host=host, porta=porta)
    print(f"Assistente IA ouvindo em http://{host}:{porta} (Ctrl+C para parar)")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()
