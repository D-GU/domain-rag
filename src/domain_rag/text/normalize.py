"""Нормализация английского текста для разрежённого (BM25) индекса.

ВАЖНО: эта функция используется в двух местах и обязана быть идентичной —
при построении BM25-индекса (indexer) и при обработке запроса (retrieval/hybrid).
Стеммированный текст идёт ТОЛЬКО в BM25; в Chroma и в генерацию — исходный текст.
"""

from __future__ import annotations

import re

import Stemmer

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STEMMER = Stemmer.Stemmer("english")

# Компактный список английских стоп-слов (без внешних зависимостей).
_STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of to in on at by for with about
    against between into through during before after above below from up down out
    over under again further once here there all any both each few more most other
    some such no nor not only own same so than too very can will just is are was were
    be been being have has had do does did this that these those it its as i we you he
    she they them his her their our your my me him us also which who whom whose what
    """.split()
)


def normalize_for_bm25(text: str) -> list[str]:
    """text -> список нормализованных токенов (lower + токенизация + стоп-слова + стемминг)."""
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    if not tokens:
        return []
    return _STEMMER.stemWords(tokens)
