"""SHA-256 subtitle result cache to avoid re-spending ASR/LLM quota on duplicate uploads."""

import hashlib
import os
import shutil
from pathlib import Path

from .config import CACHE_DIR


def audio_sha256(file_path: str) -> str:
    """Hash extracted audio in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_cached_ass(audio_hash: str) -> Path | None:
    """Return cached .ass file path if present and non-empty."""
    if not audio_hash:
        return None
    target = Path(CACHE_DIR) / f"{audio_hash}.ass"
    return target if target.exists() and target.stat().st_size > 0 else None


def save_cached_ass(audio_hash: str, ass_path: str) -> None:
    """Save finished .ass file into the SHA-256 cache directory."""
    if not audio_hash or not os.path.exists(ass_path):
        return
    cache_root = Path(CACHE_DIR)
    cache_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ass_path, cache_root / f"{audio_hash}.ass")
