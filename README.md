# Assistente IA — RAG sobre documentos

Assistente de perguntas e respostas sobre documentos em português, construído com a técnica **RAG** (Retrieval-Augmented Generation): os documentos são divididos em trechos, indexados e recuperados por similaridade; a resposta é montada **somente a partir dos trechos recuperados, sempre com citações das fontes**.

O projeto roda **100% local e sem nenhuma chave de API**: a busca usa TF-IDF com similaridade de cosseno implementados no próprio projeto (só biblioteca padrão do Python) e as respostas são extrativas, com citações. Se você configurar um provedor de embeddings/LLM compatível com a API da OpenAI por variáveis de ambiente, o sistema passa a usar busca semântica densa e geração de respostas com LLM — mantendo as citações.

> **Honestidade sobre o modo padrão:** sem LLM configurado, o assistente **não gera texto novo**. Ele seleciona as sentenças mais relevantes dos documentos e as apresenta com citações numeradas. Se nada relevante for encontrado, ele responde que não encontrou — nunca inventa conteúdo.

## Funcionalidades

- **Ingestão** de `.md` e `.txt` (`.pdf` com a biblioteca opcional `pypdf`), com chunking por seção/parágrafo, overlap configurável e metadados (arquivo, seção, posição) para citações precisas
- **Busca local** TF-IDF + cosseno em Python puro, com tokenização pt-BR (remoção de acentos e stopwords)
- **Respostas com citações** `[1]`, `[2]`… ligadas a arquivo + seção + trecho + score, e um índice de confiança
- **Modo honesto sem resultado**: abaixo do limiar de relevância, responde que não encontrou
- **Embeddings e LLM opcionais** via variáveis de ambiente (endpoints compatíveis com OpenAI)
- **API HTTP** (`http.server` da stdlib): `POST /documentos`, `DELETE /documentos/<nome>`, `POST /perguntar`, `GET /documentos`, `GET /saude`
- **Interface web** simples (HTML/JS puro) servida pela própria API
- **CLI** equivalente: `indexar`, `perguntar`, `avaliar`, `servir`
- **Avaliação de qualidade** com conjunto de perguntas rotuladas e métricas de recuperação
- **Base de exemplo incluída**: 4 documentos pt-BR de suporte de TI, prontos para demonstrar sem setup

## Arquitetura

```mermaid
flowchart LR
    subgraph Ingestão
        A[Documentos .md/.txt/.pdf] --> B[Chunking por seção<br/>+ overlap]
        B --> C[Trechos com metadados]
    end
    subgraph Índice
        C --> D[TF-IDF local]
        C -. opcional .-> E[Embeddings via API]
    end
    subgraph Consulta
        F[Pergunta] --> G[Busca por cosseno<br/>top-k trechos]
        D --> G
        E -.-> G
        G --> H{Relevante?}
        H -- não --> I["Não encontrei<br/>(resposta honesta)"]
        H -- sim --> J[Resposta extrativa<br/>com citações]
        H -- sim + LLM --> K[Resposta gerada<br/>ancorada no contexto]
    end
```

Módulos (`src/assistente_ia/`):

| Módulo | Responsabilidade |
| --- | --- |
| `texto.py` | Normalização, tokenização pt-BR, stopwords, divisão em sentenças |
| `documentos.py` | Leitura de arquivos e chunking com metadados |
| `tfidf.py` | Índice TF-IDF e busca por similaridade de cosseno |
| `provedores.py` | Clientes opcionais de embeddings/LLM (compatíveis com OpenAI) |
| `rag.py` | Pipeline: indexar → buscar → responder com citações |
| `avaliacao.py` | Precisão@k e acerto de fonte sobre perguntas rotuladas |
| `api.py` | Servidor HTTP e interface web |
| `cli.py` | Interface de linha de comando |

## Como rodar

Requer Python 3.11+. Nenhuma dependência obrigatória.

```bash
# testes
pip install pytest
python -m pytest -q

# usar a CLI com a base de exemplo
PYTHONPATH=src python -m assistente_ia indexar
PYTHONPATH=src python -m assistente_ia perguntar "Como recupero um arquivo apagado?"
PYTHONPATH=src python -m assistente_ia avaliar

# subir API + interface web em http://127.0.0.1:8000
PYTHONPATH=src python -m assistente_ia servir
```

Ou instale o pacote (`pip install .`) e use o comando `assistente-ia`.

Com Docker:

```bash
docker build -t assistente-ia .
docker run --rm -p 8000:8000 assistente-ia
```

### Exemplos de uso da API

```bash
curl -X POST http://127.0.0.1:8000/perguntar \
  -H 'Content-Type: application/json' \
  -d '{"pergunta": "Esqueci minha senha, como redefino?"}'

curl -X POST http://127.0.0.1:8000/documentos \
  -H 'Content-Type: application/json' \
  -d '{"nome": "ferias.md", "texto": "# Férias\n\nSão 30 dias de férias por ano."}'

# remover um documento do índice (404 se ele não existir)
curl -X DELETE http://127.0.0.1:8000/documentos/ferias.md
```

## Como o RAG funciona aqui

1. **Chunking**: cada documento é dividido por seções (títulos markdown) e parágrafos, com trechos de até 600 caracteres e overlap de 120. Cada trecho guarda arquivo, seção e posição — é isso que permite citar a fonte exata.
2. **Indexação**: os trechos viram vetores TF-IDF esparsos (TF sublinear, IDF suavizado). Com embeddings configurados, viram vetores densos do provedor.
3. **Recuperação**: a pergunta é vetorizada do mesmo jeito e comparada por similaridade de cosseno; os `k` trechos mais similares são candidatos. Trechos abaixo do limiar de relevância (0,08) são descartados.
4. **Resposta**: sem LLM, as sentenças dos trechos são pontuadas pela cobertura dos termos da pergunta e as 3 melhores compõem a resposta, cada uma com sua citação `[n]`. Com LLM, o modelo recebe os trechos numerados e a instrução de responder só com base neles, citando as fontes.
5. **Confiança**: o score do melhor trecho recuperado acompanha a resposta, para quem consome decidir o quanto confiar.

## Avaliação de qualidade

O conjunto em `avaliacao/perguntas.json` traz 14 perguntas sobre a base de exemplo, cada uma com a fonte esperada. O comando `avaliar` mede se a fonte correta aparece em 1º lugar e entre os 3 primeiros resultados.

Resultado medido nesta base (TF-IDF local, sem LLM):

```
Avaliação com 14 perguntas: fonte correta em 1º lugar em 14 (100%);
fonte correta entre os 3 primeiros em 14 (100%).
```

É uma base pequena e temática, então o número serve como regressão do pipeline, não como promessa para bases reais maiores — o comando existe justamente para você medir na sua base.

## Testes

**99 testes automatizados** (unitários e de integração, incluindo API HTTP real e CLI), todos verdes. A API valida as requisições antes de processar: corpo que não é objeto JSON, campos com tipo errado e `Content-Length` inválido retornam 400, corpo acima do limite retorna 413, e as rotas ignoram a query string.

```bash
python -m pytest -q
# 99 passed
```

## Provedores opcionais (embeddings/LLM)

Copie `.env.example` para `.env` e preencha os endpoints compatíveis com a API da OpenAI:

| Variável | Uso |
| --- | --- |
| `EMBEDDINGS_API_URL` / `EMBEDDINGS_API_KEY` / `EMBEDDINGS_MODEL` | Busca semântica densa via `/embeddings` |
| `LLM_API_URL` / `LLM_API_KEY` / `LLM_MODEL` | Geração de respostas via `/chat/completions` |

Sem essas variáveis, nada muda: o sistema continua local e extrativo.

## Decisões técnicas

- **Stdlib primeiro**: TF-IDF e cosseno em Python puro, vetores esparsos como dicionários. Sem numpy: o objetivo é um pipeline auditável e fácil de estudar; para bases grandes, embeddings + um índice vetorial de verdade seriam o próximo passo.
- **Citação como contrato**: nenhuma resposta sai sem fontes (exceto a resposta honesta de "não encontrei", que não tem fontes justamente porque nada foi encontrado).
- **Limiar de relevância**: preferimos admitir que não sabemos a responder com um trecho fraco — em RAG, alucinação costuma nascer de contexto ruim.
- **Chunking por seção**: respeitar a estrutura do documento melhora tanto a recuperação quanto a qualidade da citação (arquivo + seção).
- **HTTP da stdlib**: `http.server` com threads é suficiente para demonstração e mantém o projeto sem dependências; a camada de API é fina e trocável por FastAPI/Flask sem tocar no núcleo.

## Limitações honestas

- TF-IDF é busca lexical: sinônimos sem termos em comum podem não ser recuperados (embeddings opcionais resolvem isso).
- A resposta extrativa costura sentenças existentes; ela não resume nem raciocina sobre múltiplos trechos como um LLM faria.
- O índice é em memória: reiniciar o processo exige reindexar (rápido para bases pequenas; persistência é um próximo passo natural).
- PDF depende da biblioteca opcional `pypdf`; PDFs escaneados (imagem) não são suportados.
- Sem autenticação na API: adequada para uso local/estudo, não para exposição pública sem uma camada de proteção.

## Estrutura

```
assistente-ia/
├── src/assistente_ia/     # núcleo (texto, documentos, tfidf, rag, api, cli...)
├── docs_exemplo/          # base de conhecimento de exemplo (suporte de TI)
├── avaliacao/             # perguntas rotuladas para medir a recuperação
├── web/index.html         # interface web
├── tests/                 # 99 testes
├── Dockerfile
└── pyproject.toml
```

## Licença

MIT.
