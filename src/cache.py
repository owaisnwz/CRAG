import json
import hashlib
import logging
import os
from typing import Optional

from src.config import CACHE_PATH

logger = logging.getLogger(__name__)


def _load() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(store: dict) -> None:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def _key(question: str) -> str:
    return hashlib.sha256(question.strip().lower().encode()).hexdigest()


def get(question: str) -> Optional[dict]:
    """Return cached result dict or None."""
    store = _load()
    result = store.get(_key(question))
    if result:
        logger.info("Cache HIT for question: %s", question)
    return result


def set(question: str, result: dict) -> None:
    """Persist a result dict keyed by question."""
    store = _load()
    store[_key(question)] = result
    _save(store)
    logger.info("Cache SET for question: %s", question)


def clear() -> None:
    """Wipe the entire cache."""
    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)
    logger.info("Cache cleared.")
