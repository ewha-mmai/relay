from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class CacheStore:
    """Format-independent cache facade. Only existing pt-v1 is enabled."""

    def __init__(self, root: str | Path, cache_format: str = "pt-v1") -> None:
        if cache_format != "pt-v1":
            raise ValueError(
                "Only pt-v1 is implemented; bin-v2 conversion is disabled."
            )
        self.root = Path(root)
        self.cache_format = cache_format

    def path(self, task: str, doc_id: int) -> Path:
        return self.root / task / f"{doc_id}.pt"

    def exists(self, task: str, doc_id: int) -> bool:
        return self.path(task, doc_id).is_file()

    def load(self, task: str, doc_id: int) -> dict[str, Any]:
        path = self.path(task, doc_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        return torch.load(path, map_location="cpu", weights_only=True)
