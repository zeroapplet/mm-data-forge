import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

logger = logging.getLogger(__name__)


class DatasetWriter:
    """Writes generated samples to JSONL files with optional sharding."""

    def __init__(self, output_dir: str, shard_size: int = 10000):
        self.output_dir = Path(output_dir)
        self.shard_size = shard_size
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._shard_idx = 0
        self._buf: List[Dict] = []

    def write(self, sample) -> None:
        self._buf.append(sample.to_dict())
        if len(self._buf) >= self.shard_size:
            self._flush()

    def write_batch(self, samples) -> None:
        for s in samples:
            self.write(s)

    def _flush(self) -> None:
        if not self._buf:
            return
        path = self.output_dir / f"shard_{self._shard_idx:04d}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in self._buf:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"Wrote {len(self._buf)} samples to {path}")
        self._buf.clear()
        self._shard_idx += 1

    def close(self) -> None:
        self._flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class DatasetLoader:
    """Reads datasets from JSONL shards."""

    def __init__(self, data_dir: str, modality_filter: Optional[str] = None):
        self.data_dir = Path(data_dir)
        self.modality_filter = modality_filter

    def _iter_files(self) -> Iterator[Path]:
        for path in sorted(self.data_dir.glob("*.jsonl")):
            yield path

    def __iter__(self) -> Iterator[Dict]:
        for path in self._iter_files():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if self.modality_filter and item.get("modality") != self.modality_filter:
                        continue
                    yield item

    def load_all(self) -> List[Dict]:
        return list(self)

    def count(self) -> int:
        return sum(1 for _ in self)

    def stats(self) -> Dict:
        modality_counts: Dict[str, int] = {}
        total = 0
        for item in self:
            m = item.get("modality", "unknown")
            modality_counts[m] = modality_counts.get(m, 0) + 1
            total += 1
        return {"total": total, "by_modality": modality_counts}


def batch_iter(loader, batch_size: int = 64):
    """Yield batches of items from a DatasetLoader."""
    batch = []
    for item in loader:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
