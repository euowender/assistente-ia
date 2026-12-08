"""Assistente de IA com RAG: pergunta e resposta sobre documentos.

Funciona 100% local (TF-IDF + cosseno, só biblioteca padrão) e aceita
embeddings/LLM opcionais via variáveis de ambiente. Sem LLM, responde de
forma extrativa com citações das fontes — nunca inventa conteúdo.
"""

__version__ = "1.0.0"
