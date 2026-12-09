"""Retrieval-augmented part grounding (RAG support retrieval + optional few-shot matcher)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level edit distance between two normalized strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class RetrievedPart:
    """Result of matching a natural-language part phrase against the support database."""

    query: str
    matched_alias: str
    token_overlap: int
    edit_distance: int
    image_paths: tuple[Path, ...]
    mask_paths: tuple[Path, ...]


class SupportRetriever:
    """Retrieve RGB + mask support pairs for a named object part."""

    def __init__(self, database_root: str | Path | None = None, *, aliases: dict[str, list[Path]] | None = None):
        self.database_root = Path(database_root) if database_root is not None else None
        self._index: dict[str, list[tuple[Path, Path]]] = {}
        if aliases is not None:
            for alias, paths in aliases.items():
                self._index[alias] = [(Path(p), Path(str(p) + "_mask.png")) for p in paths]
        elif self.database_root is not None and self.database_root.is_dir():
            self._scan_database(self.database_root)

    def _scan_database(self, root: Path) -> None:
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            pairs: list[tuple[Path, Path]] = []
            for img in sorted(entry.iterdir()):
                if img.name.startswith(".") or "mask" in img.name or img.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                mask = entry / f"{img.name}_mask.png"
                if mask.is_file():
                    pairs.append((img, mask))
            self._index[entry.name] = pairs

    @property
    def aliases(self) -> list[str]:
        return sorted(self._index.keys())

    def match_alias(self, part_description: str) -> tuple[str, int, int]:
        """Match `part_description` against database aliases by token overlap and edit distance."""
        if not self._index:
            raise ValueError("Support database is empty; populate aliases or pass a valid database_root.")
        query = " ".join(part_description.lower().strip().split())
        query_tokens = set(query.replace("'", "").replace('"', "").split())

        best_alias = None
        best_key = None
        best_overlap = 0
        best_dist = 0
        for alias in sorted(self._index.keys()):
            alias_norm = " ".join(alias.lower().strip().split())
            alias_tokens = set(alias_norm.split())
            overlap = len(query_tokens & alias_tokens)
            dist = levenshtein_distance(query, alias_norm)
            # Higher token overlap wins; break ties by smaller edit distance, then alias name.
            rank_key = (-overlap, dist, alias)
            if best_key is None or rank_key < best_key:
                best_key = rank_key
                best_alias = alias
                best_overlap = overlap
                best_dist = dist
        return best_alias, best_overlap, best_dist

    def retrieve(self, part_description: str, max_shots: int = 5) -> RetrievedPart:
        """Return up to `max_shots` RGB/mask support pairs for the matched part alias."""
        alias, overlap, dist = self.match_alias(part_description)
        pairs = self._index[alias][:max_shots]
        return RetrievedPart(
            query=part_description,
            matched_alias=alias,
            token_overlap=overlap,
            edit_distance=dist,
            image_paths=tuple(img for img, _ in pairs),
            mask_paths=tuple(mask for _, mask in pairs),
        )


def load_support_arrays(retrieved: RetrievedPart) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load retrieved RGB and mask images as NumPy arrays (requires Pillow or OpenCV)."""
    from PIL import Image

    images = [np.asarray(Image.open(path).convert("RGB")) for path in retrieved.image_paths]
    masks = [np.asarray(Image.open(path).convert("L")) > 0 for path in retrieved.mask_paths]
    return images, masks
