"""API HTTP com http.server (biblioteca padrão) + interface web estática.

Endpoints:
  GET  /saude       → estado do serviço e contadores
  GET  /documentos  → lista documentos indexados
  POST /documentos  → ingere {"nome": "...", "texto": "..."}
  POST /perguntar   → {"pergunta": "...", "k": 4} → resposta com citações
  GET  /            → interface web (web/index.html)
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .rag import AssistenteRAG

RAIZ = Path(__file__).resolve().parents[2]


def _pagina_web() -> Path:
    for candidato in (RAIZ / "web" / "index.html", Path.cwd() / "web" / "index.html"):
        if candidato.is_file():
            return candidato
    return RAIZ / "web" / "index.html"


PAGINA_WEB = _pagina_web()
LIMITE_CORPO_BYTES = 2_000_000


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
            self.end_headers()
            self.wfile.write(dados)

        def _ler_json(self) -> dict[str, Any] | None:
            tamanho = int(self.headers.get("Content-Length") or 0)
            if tamanho <= 0 or tamanho > LIMITE_CORPO_BYTES:
                return None
            try:
                return json.loads(self.rfile.read(tamanho).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return None

        def log_message(self, *args: object) -> None:  # silencia logs
            pass

        # -- rotas -----------------------------------------------------
        def do_GET(self) -> None:
            if self.path == "/saude":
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
            elif self.path == "/documentos":
                self._enviar_json(200, {"documentos": assistente.listar_documentos()})
            elif self.path in ("/", "/index.html"):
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
            self.end_headers()
            self.wfile.write(dados)

        def do_POST(self) -> None:
            corpo = self._ler_json()
            if corpo is None:
                self._enviar_json(400, {"erro": "Corpo JSON inválido ou ausente"})
                return
            if self.path == "/documentos":
                nome = str(corpo.get("nome", "")).strip()
                texto = str(corpo.get("texto", ""))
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
            elif self.path == "/perguntar":
                pergunta = str(corpo.get("pergunta", ""))
                try:
                    k = int(corpo.get("k", 4))
                except (TypeError, ValueError):
                    k = 4
                k = max(1, min(k, 10))
                try:
                    resposta = assistente.perguntar(pergunta, k=k)
                except ValueError as exc:
                    self._enviar_json(400, {"erro": str(exc)})
                    return
                self._enviar_json(200, _resposta_para_json(resposta))
            else:
                self._enviar_json(404, {"erro": "Rota não encontrada"})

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
