# План: убрать agentic-архитектуру (LangGraph → линейный RAG)

> Статус: план (proposal). Дата: 2026-06-19.
> Решение: **LangGraph убираем полностью**, `ask()` становится обычной линейной функцией.

## 1. Зачем

Текущий граф: `retrieve → grade → (rewrite-петля) → generate`. Агентные узлы (`grade`,
`rewrite`) дают мало пользы в нашем сценарии и при этом:
- добавляют 1–2 лишних вызова LLM на каждый запрос (латентность, стоимость);
- вносят недетерминизм: грейдер может ошибочно счесть релевантный контекст «irrelevant»
  и запустить бесполезный перезапрос;
- качество выдачи уже обеспечивают **гибридный поиск (RRF)** + **реранкер**.

Линейный `retrieve → generate` проще, быстрее, предсказуемее и легче отлаживать.

## 2. Что удаляем / что остаётся

**Удаляем:**
- пакет `src/domain_rag/graph/` целиком (`agent.py`, `nodes.py`, `state.py`, `__init__.py`):
  узлы `grade_documents_node`, `rewrite_query_node`, маршрутизацию и `StateGraph`;
- `src/domain_rag/llm.py` (shim `get_llm`) — больше не используется;
- зависимость `langgraph` из `pyproject.toml`;
- `rag.max_rewrites` из `config.py` и `config.yaml` (петли больше нет).

**Остаётся без изменений:**
- ingest / чистка / чанкинг / индексация;
- `retrieval/hybrid.py` (dense + BM25 + RRF) и удалённый реранкер;
- `clients/` (T-pro, эмбеддер, реранкер).

## 3. Целевой поток

```mermaid
flowchart LR
    Q[Вопрос] --> R[hybrid_retrieve<br/>dense + BM25 + RRF + rerank]
    R --> C[Сборка контекста]
    C --> G[generate — T-pro]
    G --> A[Ответ]
```

## 4. Новый модуль `src/domain_rag/rag.py`

Линейный пайплайн (переносит `GENERATION_PROMPT` и генерацию из бывшего `graph/nodes.py`):

```python
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from domain_rag.clients.llm import get_rag_llm
from domain_rag.config import AppSettings
from domain_rag.retrieval.hybrid import hybrid_retrieve

GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a domain expert assistant. Answer ONLY from the provided context. "
     "If the context is insufficient, say you do not have enough information. "
     "Respond in the same language as the question."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def answer_question(question: str, settings: AppSettings | None = None) -> dict:
    settings = settings or AppSettings.load()
    docs = hybrid_retrieve(question, settings)
    context = "\n\n---\n\n".join(d["text"] for d in docs)
    chain = GENERATION_PROMPT | get_rag_llm(settings) | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return {
        "question": question,
        "answer": answer,
        "context": context,
        "documents": docs,
    }
```

> Имя `ask` можно сохранить как алиас `ask = answer_question`, чтобы минимизировать правки,
> либо переименовать вызов в CLI. Рекомендую переименовать в `answer_question` (явнее).

## 5. Изменения по файлам

| Файл | Изменение |
|------|-----------|
| `src/domain_rag/rag.py` | **NEW** — линейный пайплайн `answer_question` |
| `src/domain_rag/graph/` | **DELETE** — весь пакет |
| `src/domain_rag/llm.py` | **DELETE** — shim больше не нужен |
| `src/domain_rag/cli.py` | `query`: импорт `answer_question` вместо `ask`; убрать вывод `grade` |
| `src/domain_rag/config.py` | убрать `max_rewrites` из `RagSettings` |
| `config.yaml` | убрать строку `max_rewrites` |
| `pyproject.toml` | убрать `langgraph` |
| `README.md` | mermaid и описание без grade/rewrite; убрать `graph/` из структуры |
| `docs/architecture-refactoring-plan.md` | отметить, что граф заменён линейным пайплайном |

## 6. План по коммитам

### CA1 — `feat(rag): linear retrieve→generate pipeline`
- Добавить `rag.py` (`answer_question` + `GENERATION_PROMPT`).
- `cli.query` переключить на `answer_question`, убрать вывод grade.
- Проверка: `domain-rag query "..."` отвечает (на мини-индексе).

### CA2 — `refactor: remove LangGraph agentic graph`
- Удалить пакет `graph/` и `llm.py`.
- Убрать `langgraph` из `pyproject.toml`; `rag.max_rewrites` из `config.py` и `config.yaml`.
- `pip install -e .`; проверка импортов и `domain-rag --help`.

### CA3 — `docs: update for linear RAG`
- README (mermaid/структура) + пометка в архитектурном плане.

## 7. Проверка
- `domain-rag --help` — команды `ingest/index/query/pipeline` на месте.
- На мини-индексе: `answer_question("...")` → корректный ответ из контекста, без вызовов
  grade/rewrite (один вызов LLM на запрос).
- `grep -rn "langgraph\|graph\." src/` — пусто.
