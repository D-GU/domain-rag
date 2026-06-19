# Domain RAG

Модульный **агентный RAG** по узкой технической области (электромембранные процессы),
работающий на **удалённых моделях** (без локальных LLM).

| Слой | Реализация |
|------|-----------|
| Оркестрация | **LangGraph** (retrieve → grade → rewrite-петля с лимитом → generate) |
| Конвертация | **Docling** (PDF/DOCX → Markdown, OCR сканов автоматически) |
| Очистка | **оконная чистилка** на `gpt-5.4-nano` (ProxyAPI), без перевода |
| Чанкинг | по абзацам, с метаданными из структуры Markdown (`section_path`) |
| LLM RAG-графа | **T-pro-it-2.1** (OpenAI-совместимый эндпоинт + Bearer) |
| Эмбеддинги | **text-embedding-3-large** (ProxyAPI), dim 3072 |
| Хранилище | **ChromaDB** (dense, исходный текст) + **BM25** (стеммированное поле, EN) |
| Поиск | гибрид dense + BM25, слияние **RRF** |
| Реранкер | **удалённый** `/v1/rerank` (с graceful fallback к порядку RRF) |
| Оценка | **RAGAS** (judge = T-pro, embeddings = ProxyAPI) |

## Архитектура

```mermaid
flowchart TB
    subgraph ingest [Ингест]
        A[PDF/DOCX] --> B[Docling → Markdown]
        B --> C[Оконная чистка gpt-5.4-nano]
    end
    subgraph index [Индексация]
        C --> D[Чанкер по абзацам + метаданные]
        D --> E[(Chroma dense — исходный текст)]
        D --> F[(BM25 — стемминг EN)]
    end
    subgraph rag [LangGraph RAG]
        Q[Вопрос] --> R[Hybrid retrieve + RRF]
        R --> RR[Remote reranker]
        RR --> GR[Grade T-pro]
        GR -->|irrelevant + есть лимит| RW[Rewrite] --> R
        GR -->|relevant / лимит исчерпан| GEN[Generate T-pro]
    end
    E --> R
    F --> R
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Конфигурация

Секреты и эндпоинты — в `.env` (в git не коммитится). Скопируйте шаблон и заполните:

```bash
cp .env.example .env
```

```
# Базовая модель (RAG-граф) + реранкер — один публичный хост, Bearer-авторизация
MODEL=T-pro-it-2.1-Q4_K_M
BASE_URL=http://HOST:8080
RERANKER_URL=http://HOST:8081/v1/rerank
BEARER_TOKEN=...

# ProxyAPI (OpenAI-совместимый): общий ключ для эмбеддера и чистки
EMBED_OPENAI_API_KEY=sk-...
EMBED_OPENAI_BASE_URL=https://api.proxyapi.ru/openai/v1
EMBED_OPENAI_MODEL=text-embedding-3-large   # эмбеддер
CLEAN_OPENAI_MODEL=gpt-5.4-nano             # LLM очистки
```

Несекретные настройки (размеры поиска, окна чистки, чанкинг) — в `config.yaml`
(или `config.local.yaml` для локальных переопределений).

## Запуск

```bash
# 1. Положить PDF/DOCX в data/raw/, затем конвертировать и очистить
domain-rag ingest                 # PDF → Markdown → оконная чистка
domain-rag ingest --skip-clean    # только конвертация (без LLM-очистки)

# 2. Чанкинг + индексация (Chroma + BM25)
domain-rag index

# 3. Вопрос
domain-rag query "What sets the limiting current density at an ion-exchange membrane?"

# 4. Оценка RAGAS на бенчмарке
domain-rag evaluate --benchmark data/benchmark/qa_pairs.jsonl
```

Полный прогон одной командой:

```bash
domain-rag pipeline --question "Your test question"
```

## Структура

```
src/domain_rag/
  clients/      # удалённые сервисы: LLM (T-pro), эмбеддер, реранкер
  ingestion/    # Docling-конвертация + оконная чистка
  text/         # нормализация/стемминг для BM25
  indexing/     # чанкинг по абзацам, Chroma + BM25
  retrieval/    # гибрид RRF + удалённый реранк
  graph/        # LangGraph (retrieve→grade→rewrite→generate)
  evaluation/   # RAGAS
  cli.py        # команды Typer
docs/           # архитектурный план рефакторинга и план по коммитам
```

## Заметки

- **Очистка** режет документ на окна по границам абзацев (overlap — read-only контекст),
  чинит артефакты PDF-майнинга и сохраняет структуру Markdown (заголовки/таблицы/списки).
- **Чанкинг** ведёт стек заголовков → `section_title` / `section_path` в метаданных чанка;
  таблицы и списки не дробятся, мелкие абзацы склеиваются, крупные режутся по предложениям.
- **Стемминг** (английский Snowball) применяется ТОЛЬКО к BM25-полю; в Chroma и в генерацию
  идёт исходный текст.
- **Реранкер** удалённый; при недоступности эндпоинта поиск деградирует до порядка RRF.

## Известные ограничения

- `evaluate` требует совместимых версий `ragas`/`langchain-community` (текущая пара даёт
  ошибку импорта `ChatVertexAI`) и валидного бенчмарка под англоязычный корпус — текущий
  `qa_pairs.jsonl` устарел (русский) и содержит невалидный JSON.
