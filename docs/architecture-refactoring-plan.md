# Архитектурный план рефакторинга `domain-rag`

> Статус: план (proposal). Дата: 2026-06-19.
> Корпус: 100 PDF на **английском** языке (электромембранные процессы / электроконвекция).

## 1. Цель рефакторинга

Перевести существующий локальный RAG-конвейер на **удалённые модели** и переработать
конвейер обработки документов под новый поток:

```
PDF → Markdown (Docling) → оконная чистка (LLM, без перевода)
    → чанкинг по абзацам с Markdown-метаданными
    → индексация: ChromaDB (dense, исходный текст) + BM25 (стемминг, EN)
    → гибридный поиск (RRF) → удалённый реранкер → генерация (удалённая LLM)
```

Ключевые принципы:
- **Никаких локальных LLM.** Все вызовы LLM/эмбеддингов/реранка — по HTTP к удалённым сервисам.
- **Секреты только в `.env`** (в git не попадают). `.env.example` — плейсхолдеры.
- **Стемминг — только для BM25-поля.** Исходный текст сохраняется для dense-эмбеддингов и генерации.
- **Чанкинг по абзацам**, метаданные берём из структуры Markdown (заголовки секций).

## 2. Целевой поток

```mermaid
flowchart TB
    subgraph ingest [Ингест]
        A[PDF] --> B[Docling → Markdown]
        B --> C[Оконная чистка<br/>remote LLM, без перевода]
    end
    subgraph index [Индексация]
        C --> D[Чанкер по абзацам<br/>+ Markdown-метаданные]
        D --> E[Исходный текст чанка]
        D --> F[Стемминг EN]
        E --> G[(ChromaDB dense<br/>ProxyAPI embeddings)]
        F --> H[(BM25 sparse)]
    end
    subgraph rag [LangGraph RAG]
        Q[Вопрос] --> R[Hybrid retrieve + RRF]
        R --> RR[Remote reranker]
        RR --> GR[Grade context<br/>remote LLM]
        GR -->|irrelevant| RW[Rewrite query]
        RW --> R
        GR -->|relevant| GEN[Generate<br/>remote LLM T-pro]
    end
    G --> R
    H --> R
```

## 3. Изменения по компонентам

| Компонент | Было | Станет |
|-----------|------|--------|
| LLM генерации (линейный RAG; ранее grade/rewrite) | `ChatOllama` qwen3:8b (локально) | `ChatOpenAI` → `T-pro-it-2.1` на `BASE_URL`, авторизация `BEARER_TOKEN` |
| LLM очистки текста | rule-based + qwen3 (локально) | `ChatOpenAI` → `gpt-5.4-nano` (ProxyAPI) |
| Vision / подписи к рисункам | `qwen2.5-vl` + `image_captioner` | **удаляется** (стек текстовый) |
| Эмбеддинги | `HuggingFaceEmbeddings` E5 (локально, CPU) | `OpenAIEmbeddings` → `text-embedding-3-large` (ProxyAPI) |
| Реранкер | локальный `CrossEncoder` (sentence-transformers) | HTTP-клиент к `RERANKER_URL` (`/v1/rerank`) |
| Чистка документа | rule-based + LLM (одним куском) | **оконная чистка** из ноутбука (без перевода) + rule-based preclean |
| Чанкинг | Docling `HybridChunker` (по токенам) | **по абзацам** с метаданными из Markdown |
| Стемминг | нет | **EN-стеммер только для BM25-поля** |
| Векторное хранилище | ChromaDB | ChromaDB (без изменений по сути) |
| Гибридный поиск + RRF | есть | сохраняется; запрос для BM25 нормализуется тем же стеммером |
| Импорты/пакет | `from src.domain_rag...` (сломан для entry point) | `from domain_rag...`, рабочий консольный скрипт |
| Оценка | RAGAS, judge=qwen3 локально | RAGAS, judge = удалённая LLM + ProxyAPI embeddings |

## 4. Структура модулей (целевая)

```
src/domain_rag/
  config.py              # .env-driven настройки: llm / embeddings / reranker / retrieval
  clients/               # NEW — тонкие обёртки над удалёнными сервисами
    llm.py               # фабрики ChatOpenAI: get_rag_llm (T-pro) + get_cleaner_llm (gpt-5.4-nano)
    embeddings.py        # фабрика OpenAIEmbeddings (text-embedding-3-large, ProxyAPI)
    reranker.py          # HTTP-клиент к RERANKER_URL (/v1/rerank)
  text/                  # NEW — нормализация текста
    normalize.py         # tokenize + EN-стемминг + стоп-слова (для BM25)
  ingestion/
    converter.py         # PDF → Markdown (Docling), без экспорта картинок
    cleaner.py           # оконная чистка (make_windows + clean_chain, без перевода)
    # image_captioner.py — УДАЛЯЕТСЯ
  indexing/
    chunker.py           # NEW: чанкинг по абзацам + Markdown-метаданные
    embeddings.py        # делегирует в clients/embeddings
    indexer.py           # Chroma (raw) + BM25 (stemmed); персист
  retrieval/
    hybrid.py            # dense + BM25 (+ нормализация запроса) + RRF
    reranker.py          # делегирует в clients/reranker
  rag.py                 # линейный пайплайн retrieve → generate (см. docs/remove-agentic-plan.md)
  # graph/ — УДАЛЕНО: agentic-граф заменён линейным rag.py
  # evaluation/ — ВРЕМЕННО УДАЛЕНО (RAGAS будет введён позже)
  cli.py
```

## 5. Конфигурация и секреты

Все секреты читаются из `.env` через `pydantic-settings` (+ `python-dotenv`). `.env` в `.gitignore`.

`.env` (реальные значения, НЕ коммитим):
```
# Базовая LLM + реранкер (один публичный хост)
MODEL=T-pro-it-2.1-Q4_K_M
BASE_URL=http://46.147.193.214:8080
RERANKER_URL=http://46.147.193.214:8081/v1/rerank
BEARER_TOKEN=...

# ProxyAPI (OpenAI-совместимый): общий ключ для эмбеддера и чистки
EMBED_OPENAI_API_KEY=...
EMBED_OPENAI_BASE_URL=https://api.proxyapi.ru/openai/v1
EMBED_OPENAI_MODEL=text-embedding-3-large   # эмбеддер
CLEAN_OPENAI_MODEL=gpt-5.4-nano             # LLM для очистки текста
```

`config.py` — секции:
- `LLMSettings` (RAG-граф): `model` (T-pro), `base_url`, `bearer_token`, `temperature`.
- `CleanerSettings`: `model` (gpt-5.4-nano), `api_key`, `base_url` (общие ProxyAPI-креды).
- `EmbeddingsSettings`: `model` (text-embedding-3-large), `api_key`, `base_url` (те же ProxyAPI-креды).
- `RerankerSettings`: `url`, `bearer_token` (тот же, что у LLM), `top_n`.
- `RetrievalSettings`: `dense_k`, `bm25_k`, `hybrid_top_k`, `rrf_k` (без изменений).
- `PathsSettings`: пути (без `images`, без vision).

> ⚠️ **Безопасность.** Текущий `.env.example` содержит реальный ключ ProxyAPI и в чате
> переданы рабочий `BEARER_TOKEN` и `EMBED_OPENAI_API_KEY`. Их нужно считать
> скомпрометированными: **отозвать/перевыпустить**, а в `.env.example` оставить плейсхолдеры.

## 6. Детали ключевых компонентов

### 6.1 Конвертация PDF → Markdown (`ingestion/converter.py`)
- Docling `DocumentConverter`, экспорт в Markdown.
- **Убрать** `generate_picture_images` / экспорт картинок (vision не используется).
- При сканах полезен OCR (как в ноутбуке Docling включает RapidOCR автоматически) — оставить дефолтный OCR-pipeline Docling.
- Сохранять «сырой» Markdown в `data/markdown/<doc_id>.md`.

### 6.2 Оконная чистка (`ingestion/cleaner.py`)
Берём наработку из `P02.ipynb` (`make_windows` + `clean_chain`), **без шага перевода**.
- LLM очистки — **`gpt-5.4-nano`** (ProxyAPI) через `clients/llm.get_cleaner_llm`, а не T-pro.
- Окна режем **по границам абзацев** (а не по символам в середине слова); overlap — только как
  read-only контекст, чтобы при склейке очищенных окон не было дублей (улучшение относительно
  посимвольного overlap в ноутбуке).
- Промпт чистки **обязан сохранять структуру Markdown** (заголовки `#`, таблицы, списки) —
  иначе сломается извлечение метаданных на чанкинге.
- Дополнительно — лёгкий rule-based preclean (срез секции References, удаление HTML-тегов),
  как сейчас в `cleaner.py`.
- LLM — удалённая T-pro через `clients/llm`.
- Результат → `data/processed/<doc_id>.md`.

### 6.3 Чанкинг по абзацам с метаданными (`indexing/chunker.py`)
- Парсим очищенный Markdown, идём по блокам, **ведём стек заголовков** (H1→H2→H3).
- Базовая единица — абзац (блок между пустыми строками). Мелкие соседние абзацы под одним
  заголовком склеиваем до целевого размера; крупные — режем по предложениям с мягким лимитом
  (например, ~1500–2000 символов / ~512 токенов, лимит конфигурируем).
- Таблицы и списки сохраняем как отдельные блоки (markdown-таблица целиком).
- Метаданные каждого чанка:
  ```
  {
    "document_id": "...",
    "source": "data/processed/<doc_id>.md",
    "chunk_index": 12,
    "section_title": "2.2 Concentration polarization",
    "section_path": "2. Theory > 2.2 Concentration polarization",
    "block_type": "paragraph" | "table" | "list",
    "n_chars": 1340
  }
  ```
- `ChunkRecord` хранит `text` (исходный) + `metadata`. Стеммированное поле строится **не здесь**,
  а на этапе индексации (для BM25).

### 6.4 Нормализация для BM25 (`text/normalize.py`)
- Функция `normalize_for_bm25(text) -> list[str]`: lower → токенизация → удаление пунктуации/
  стоп-слов (английские) → **Snowball/Porter стемминг** (например, `PyStemmer` или `nltk`).
- Используется **в двух местах** и обязана быть идентичной:
  1. индексация — стеммируем текст каждого чанка для `BM25Okapi`;
  2. поиск — стеммируем пользовательский запрос в `bm25_search`.
- В Chroma и в генерацию стеммированный текст **не попадает**.

### 6.5 Индексация (`indexing/indexer.py`)
- Dense: `Chroma.add_texts(texts=raw_chunk_texts, metadatas=..., ids=...)`, embedding_function —
  ProxyAPI. Добавление **батчами** (лимиты API), id = `<doc_id>::<index>`.
- Sparse: `BM25Okapi([normalize_for_bm25(t) for t in raw_texts])`, персист в pickle; рядом —
  `corpus.json` с `{chunk_id, document_id, text(raw), metadata}` для выдачи.
- При смене модели эмбеддингов коллекцию Chroma **пересоздавать** (разная размерность).

### 6.6 Гибридный поиск + RRF (`retrieval/hybrid.py`)
- Логика RRF сохраняется. Меняется только токенизация BM25-запроса → `normalize_for_bm25`.
- dense_k / bm25_k / hybrid_top_k / rrf_k — из конфигурации.

### 6.7 Удалённый реранкер (`clients/reranker.py` + `retrieval/reranker.py`)
- POST на `RERANKER_URL` с заголовком `Authorization: Bearer <BEARER_TOKEN>`.
- Контракт (уточнить по факту, обычно TEI/Jina-совместимый):
  ```
  request:  { "query": "...", "documents": ["...", ...], "top_n": 5 }
  response: { "results": [ { "index": 3, "relevance_score": 0.87 }, ... ] }
  ```
- Маппим `index` обратно на документы, добавляем `rerank_score`, берём `top_n`.
- Fallback: при недоступности эндпоинта — вернуть исходный порядок RRF (с логом-предупреждением),
  чтобы пайплайн не падал целиком.

### 6.8 Конвейер генерации (`rag.py`) — заменил LangGraph
- Agentic-граф (`retrieve → grade → rewrite-loop → generate`) **удалён** — см.
  `docs/remove-agentic-plan.md`.
- Теперь линейный `answer_question`: `hybrid_retrieve` → сборка контекста → генерация на
  `clients/llm.get_rag_llm` (T-pro). Один вызов LLM на запрос, без grade/rewrite.

### 6.9 Эмбеддинги (`clients/embeddings.py`)
- `OpenAIEmbeddings(model="text-embedding-3-large", api_key=..., base_url=EMBED_OPENAI_BASE_URL)`.
- Модель **`text-embedding-3-large`** (OpenAI через ProxyAPI), размерность **3072** —
  коллекцию Chroma создавать под эту размерность; при смене модели коллекцию пересоздавать.
- ⚠️ `base_url` должен быть `.../openai/v1` (без хвоста `/embeddings` — клиент сам добавит путь).
- E5-префиксы `query:`/`passage:` **больше не нужны** (это специфично для E5) — убрать.

### 6.10 Оценка RAGAS — ВРЕМЕННО УДАЛЕНО
Пакет `evaluation/`, зависимости `ragas`/`datasets`/`pandas`/`numpy` и команда `evaluate`
убраны (см. отдельный коммит). Будут введены позже вместе с новым бенчмарком под
англоязычный корпус. При возврате учесть:
- judge LLM → удалённая T-pro, embeddings → ProxyAPI (через `clients`);
- совместимые версии `ragas`/`langchain-community` (текущая пара ломала импорт `ChatVertexAI`);
- загрузчик бенчмарка должен понимать и JSON-массив, и построчный JSONL.

## 7. Зависимости (`pyproject.toml`)

Добавить:
- `langchain-openai` — ChatOpenAI + OpenAIEmbeddings.
- `python-dotenv` — загрузка `.env` (или через `pydantic-settings`).
- `PyStemmer` (или `nltk`) — английский стемминг для BM25.
- (опц.) `tiktoken` — подсчёт длины чанков в токенах.

Удалить (если не нужны транзитивно):
- `langchain-ollama` — больше нет локальных LLM.
- `sentence-transformers` — реранкер стал удалённым.
- `transformers`/`torch` — снимали под локальные эмбеддинги/HybridChunker. **Осторожно:** Docling
  может тянуть их транзитивно (OCR/layout); удалять только из прямых зависимостей.

Остаются: `docling`, `docling-core`, `langchain`/`-community`/`-chroma`, `langgraph`, `chromadb`,
`rank-bm25`, `ragas`, `datasets`, `pydantic-settings`, `pyyaml`, `typer`, `rich`, `httpx`,
`pandas`, `numpy`.

## 8. Риски и валидация

1. **Авторизация реранкера.** Реранкер на том же публичном хосте, что и LLM
   (`46.147.193.214`, порт `8081`). Предполагаем тот же `BEARER_TOKEN` — подтвердить по факту;
   уточнить контракт запроса/ответа `/v1/rerank`.
2. **Размерность эмбеддингов.** `text-embedding-3-large` → **3072** измерения. Коллекция Chroma
   привязана к размерности — при любой смене модели эмбеддера коллекцию пересоздавать.
3. **Склейка окон чистки.** Если оставить посимвольный overlap из ноутбука — на стыках будут
   дубли. План: окна по границам абзацев, overlap только как контекст.
4. **Стоимость/лимиты.** 100 PDF × оконная чистка (T-pro) + эмбеддинги (ProxyAPI) — следить за
   rate limits, добавить ретраи/бэкофф и батчинг запросов к эмбеддеру.

## 9. Сопутствующие фиксы (входят в рефакторинг)

- Исправить импорты `from src.domain_rag...` → `from domain_rag...`; починить консольный скрипт
  `domain-rag` (entry point `domain_rag.cli:app`).
- `.gitignore`: `.env`, `.venv/`, `data/chroma`, `data/bm25`, `data/markdown`, `data/processed`,
  `*.pkl`, `__pycache__`, `.idea/`, `.DS_Store`.
- Санитизировать `.env.example` (плейсхолдеры вместо реальных ключей).
- Обновить `README.md` под удалённую архитектуру и новый поток.
