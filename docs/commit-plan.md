# План по коммитам

> Репозиторий сейчас **без коммитов** (всё untracked). Поэтому первый коммит фиксирует
> санитизированный baseline, далее — атомарные шаги рефакторинга. Каждый коммит должен
> оставлять проект в импортируемом/запускаемом состоянии.
>
> Формат сообщений — Conventional Commits.

## Порядок коммитов

### C1 — `chore(repo): baseline, gitignore, sanitized env, docs`
- Добавить `.gitignore` (`.env`, `.venv/`, `data/chroma`, `data/bm25`, `data/markdown`,
  `data/processed`, `*.pkl`, `__pycache__`, `.idea/`, `.DS_Store`).
- **Санитизировать `.env.example`** — заменить реальные ключи на плейсхолдеры.
- Закоммитить `docs/architecture-refactoring-plan.md` и `docs/commit-plan.md`.
- Зафиксировать существующий код как baseline (до изменений).
- ⚠️ Убедиться, что реальный `.env` НЕ попадает в индекс.

### C2 — `chore(deps): switch deps to remote stack`
- `pyproject.toml`: добавить `langchain-openai`, `python-dotenv`, `PyStemmer` (или `nltk`),
  опц. `tiktoken`.
- Удалить прямые `langchain-ollama`, `sentence-transformers` (и `transformers`/`torch`, если не
  тянутся транзитивно Docling).
- `pip install -e .` проходит.

### C3 — `refactor(pkg): fix imports and console entry point`
- Заменить `from src.domain_rag...` → `from domain_rag...` во всех модулях.
- Починить запуск `domain-rag` (entry point `domain_rag.cli:app`).
- Проверка: `domain-rag --help` работает.

### C4 — `refactor(config): env-driven remote settings`
- Переписать `config.py`: секции `llm`, `embeddings`, `reranker` (+ существующие `retrieval`,
  `paths`); загрузка `.env` через pydantic-settings.
- Убрать `OllamaSettings`, `images` из путей, vision-поля.

### C5 — `feat(clients): remote LLM, embeddings, reranker clients`
- `clients/llm.py` — `ChatOpenAI` (T-pro, base_url + bearer).
- `clients/embeddings.py` — `OpenAIEmbeddings` (ProxyAPI).
- `clients/reranker.py` — HTTP-клиент к `/v1/rerank` (+ fallback при недоступности).
- Замена `llm.py` и `indexing/embeddings.py` на делегацию в clients.

### C6 — `refactor(ingestion): text-only PDF→Markdown, drop vision`
- `converter.py`: убрать экспорт картинок (`generate_picture_images`), оставить OCR-pipeline.
- Удалить `ingestion/image_captioner.py`.
- Убрать вызовы captioning из `cli.py ingest` (флаг `--skip-images` удалить).

### C7 — `feat(ingestion): windowed cleaner (no translation)`
- Перенести `make_windows` + clean-chain из `P02.ipynb`, без перевода.
- Окна по границам абзацев; промпт сохраняет Markdown-структуру (заголовки/таблицы).
- Оставить rule-based preclean; LLM = `clients/llm`.

### C8 — `feat(text): English stemming/normalization for BM25`
- `text/normalize.py`: `normalize_for_bm25()` (lower + токенизация + стоп-слова + Snowball/Porter).
- Юнит-тест на стабильность токенизации (одинаково для индекса и запроса).

### C9 — `feat(indexing): paragraph chunker with markdown metadata`
- Новый `chunker.py`: чанкинг по абзацам, стек заголовков → `section_title`/`section_path`,
  `block_type`, лимиты размера. Удалить зависимость от `HybridChunker`.

### C10 — `refactor(indexing): Chroma raw text + BM25 stemmed field`
- `indexer.py`: dense (исходный текст, ProxyAPI embeddings, батчинг) + BM25 по стеммированному
  полю. Персист BM25 + `corpus.json` (raw text для выдачи).

### C11 — `refactor(retrieval): query normalization + remote reranker`
- `hybrid.py`: BM25-запрос через `normalize_for_bm25`.
- `reranker.py`: делегирование в `clients/reranker`, маппинг индексов, `top_n`.

### C12 — `refactor(graph): use remote LLM in all nodes`
- Узлы grade/generate/rewrite → `clients/llm`. Ограничить число итераций rewrite.

### C13 — `refactor(evaluation): remote judge + fix benchmark loader`
- RAGAS: judge=remote LLM, embeddings=ProxyAPI.
- Загрузчик бенчмарка: поддержать и JSON-массив, и построчный JSONL.
- **Откат:** впоследствии RAGAS полностью удалён (отдельный коммит `chore: remove RAGAS`),
  будет введён позже вместе с новым англоязычным бенчмарком.

### C14 — `docs(readme): update for remote architecture`
- Обновить `README.md`: новый поток, удалённые модели, переменные `.env`, команды запуска.

## Проверки между этапами
- После C3: `domain-rag --help`.
- После C5: smoke-тест клиентов (один запрос к LLM/эмбеддеру/реранкеру) при наличии сети.
- После C7: прогон `ingest` на 1–2 PDF, глазами проверить чистый Markdown с сохранёнными заголовками.
- После C10: `domain-rag index` на маленьком подмножестве, проверить размер коллекции.
- После C11–C12: `domain-rag query "..."` end-to-end.
- После C13: `domain-rag evaluate` на нескольких вопросах.

## Замечание про ветки
Сейчас вы на `master`, основная ветка проекта — `main`. Рекомендую вести рефакторинг в отдельной
ветке (например, `refactor/remote-stack`) и влить в `main` через PR после прохождения smoke-тестов.
