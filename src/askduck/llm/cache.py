"""Saves LLM responses on disk, so the same prompt is never paid for twice."""

import hashlib
import json
from pathlib import Path

from askduck.config import CACHE_DIR


class ResponseCache:
    def __init__(self, folder: Path = CACHE_DIR):
        self.folder = folder

    @staticmethod
    def key(**request) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        path = self.folder / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, key: str, response: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        # Write, then rename, so an interrupted run can't leave half a file behind.
        temporary = self.folder / f"{key}.tmp"
        temporary.write_text(json.dumps(response, ensure_ascii=False, indent=1))
        temporary.replace(self.folder / f"{key}.json")
