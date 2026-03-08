"""
LRU cache for inference results. Same prompt + config returns instantly
without calling llama.cpp — improves perceived performance and differentiates
this app from typical local LLM UIs that re-run every time.
"""
from collections import OrderedDict

# Default: keep last 32 inference results (bounded memory)
_MAX_ENTRIES = 32


class InferenceCache:
    def __init__(self, max_entries: int = _MAX_ENTRIES):
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()

    def _key(self, prompt: str, threads: int, batch: int, model_path: str) -> tuple:
        return (prompt.strip(), threads, batch, model_path)

    def get(self, prompt: str, threads: int, batch: int, model_path: str) -> tuple | None:
        """Return (latency, tokens_sec, ttft, output_text, run_metrics, telemetry_snapshot) or None."""
        key = self._key(prompt, threads, batch, model_path)
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)  # mark recently used
        return self._cache[key]

    def set(
        self,
        prompt: str,
        threads: int,
        batch: int,
        model_path: str,
        latency: float,
        tokens_sec: float | None,
        ttft: float | None,
        output_text: str,
        run_metrics: dict,
        telemetry_snapshot: dict,
    ) -> None:
        key = self._key(prompt, threads, batch, model_path)
        # Deep copy so we don't keep references to live objects
        snapshot = dict(telemetry_snapshot)
        if isinstance(snapshot.get("gpu"), dict):
            snapshot["gpu"] = dict(snapshot["gpu"])
        self._cache[key] = (latency, tokens_sec, ttft, output_text, run_metrics, snapshot)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()


# Singleton for the app
_cache: InferenceCache | None = None


def get_inference_cache(max_entries: int = _MAX_ENTRIES) -> InferenceCache:
    global _cache
    if _cache is None:
        _cache = InferenceCache(max_entries=max_entries)
    return _cache
