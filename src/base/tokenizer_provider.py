"""Process-local, lazily initialized tokenizer sharing."""

from __future__ import annotations

import ntpath
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


@dataclass(frozen=True)
class TokenizerIdentity:
    """Stable cache identity for the currently supported tokenizer inputs."""

    loader: str
    source_kind: str
    canonical_source: str


_MISSING = object()
_tokenizer_cache: dict[TokenizerIdentity, Any] = {}
_identity_locks: dict[TokenizerIdentity, threading.Lock] = {}
_cache_guard = threading.Lock()
_cache_pid = os.getpid()


def _is_windows_drive_absolute(source: str) -> bool:
    drive, tail = ntpath.splitdrive(source)
    return bool(drive) and tail.startswith(("\\", "/"))


def _is_local_source(source: str) -> bool:
    return (
        Path(source).exists()
        or os.path.isabs(source)
        or source.startswith(("./", "../", "~"))
        or _is_windows_drive_absolute(source)
    )


def _canonical_local_source(source: str) -> str:
    expanded = os.path.expanduser(source)
    if _is_windows_drive_absolute(expanded):
        return ntpath.realpath(ntpath.abspath(expanded))
    return os.path.realpath(os.path.abspath(expanded))


def _tokenizer_identity(model_name_or_path: str) -> TokenizerIdentity:
    if not isinstance(model_name_or_path, str):
        raise TypeError("model_name_or_path must be a string")
    if not model_name_or_path:
        raise ValueError("model_name_or_path must not be empty")

    if _is_local_source(model_name_or_path):
        source_kind = "local"
        canonical_source = _canonical_local_source(model_name_or_path)
    else:
        source_kind = "huggingface"
        canonical_source = model_name_or_path

    return TokenizerIdentity(
        loader="AutoTokenizer",
        source_kind=source_kind,
        canonical_source=canonical_source,
    )


def _reset_process_state() -> None:
    global _tokenizer_cache, _identity_locks, _cache_guard, _cache_pid

    _tokenizer_cache = {}
    _identity_locks = {}
    _cache_guard = threading.Lock()
    _cache_pid = os.getpid()


def _ensure_current_process() -> None:
    if _cache_pid != os.getpid():
        _reset_process_state()


def _load_tokenizer(model_name_or_path: str) -> Any:
    return AutoTokenizer.from_pretrained(model_name_or_path)


def get_shared_tokenizer(model_name_or_path: str) -> Any:
    """Return one fully initialized tokenizer per identity and process."""

    identity = _tokenizer_identity(model_name_or_path)
    _ensure_current_process()

    with _cache_guard:
        cached = _tokenizer_cache.get(identity, _MISSING)
        if cached is not _MISSING:
            return cached
        identity_lock = _identity_locks.setdefault(identity, threading.Lock())

    with identity_lock:
        with _cache_guard:
            cached = _tokenizer_cache.get(identity, _MISSING)
            if cached is not _MISSING:
                return cached

        tokenizer = _load_tokenizer(model_name_or_path)

        with _cache_guard:
            _tokenizer_cache[identity] = tokenizer
        return tokenizer


def clear_tokenizer_cache() -> None:
    """Clear process-local state when no tokenizer access is in flight."""

    global _cache_pid

    _ensure_current_process()
    with _cache_guard:
        _tokenizer_cache.clear()
        _identity_locks.clear()
        _cache_pid = os.getpid()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_process_state)
