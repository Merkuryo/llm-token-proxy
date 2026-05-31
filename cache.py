"""
Redis-backed response cache for the LLM Token Proxy.

Normalises prompts before hashing so that minor whitespace or punctuation
differences resolve to the same cache key, improving hit rates.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import redis as redis_lib


class CacheLayer:
    """Thread-safe, Redis-backed cache for LLM API responses."""

    def __init__(self, redis_url: str, ttl_seconds: int = 3600) -> None:
        """
        Initialize the cache layer.

        Args:
            redis_url: Redis connection URL (e.g., ``redis://localhost:6379``).
            ttl_seconds: Time-to-live for cached entries in seconds.
        """
        self.ttl = ttl_seconds
        self._client: redis_lib.Redis | None = None
        try:
            self._client = redis_lib.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        except Exception:  # noqa: BLE001
            self._client = None

    # ------------------------------------------------------------------
    # Key generation
    # ------------------------------------------------------------------

    def normalize_prompt(self, text: str) -> str:
        """
        Normalise text for cache key generation.

        Converts to lowercase, collapses whitespace, and removes punctuation
        variants that don't change semantic meaning.
        """
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[!?,;:]+", "", text)
        return text

    def make_cache_key(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> str:
        """
        Create a deterministic SHA-256 cache key.

        The key encodes: provider, model, normalised message contents,
        and relevant generation parameters (temperature, max_tokens).

        Args:
            provider: Provider name (``openai``, ``anthropic``, ``ollama``).
            model: Model identifier string.
            messages: List of message dicts with ``role`` and ``content``.
            params: Generation parameters to include in the key.

        Returns:
            64-character hex SHA-256 digest.
        """
        normalised: list[dict[str, str]] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                content = self.normalize_prompt(content)
            elif isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        parts.append(self.normalize_prompt(block.get("text", "")))
                content = " ".join(parts)
            normalised.append({"role": msg.get("role", ""), "content": content})

        key_data = {
            "provider": provider,
            "model": model,
            "messages": normalised,
            "params": {k: v for k, v in sorted(params.items())},
        }
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    def get(self, key: str) -> dict[str, Any] | None:
        """
        Retrieve a cached response by key.

        Returns:
            Parsed response dict, or ``None`` if not found or Redis unavailable.
        """
        if not self.is_available():
            return None
        try:
            assert self._client is not None
            value = self._client.get(f"llm_proxy:{key}")
            if value:
                return json.loads(value)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001
            pass
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        """
        Store a response in the cache with TTL.

        Silently ignores errors to avoid failing requests on cache issues.
        """
        if not self.is_available():
            return
        try:
            assert self._client is not None
            self._client.setex(
                f"llm_proxy:{key}",
                self.ttl,
                json.dumps(value, ensure_ascii=True),
            )
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Health & stats
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return ``True`` if Redis is reachable, ``False`` otherwise."""
        if self._client is None:
            return False
        try:
            return bool(self._client.ping())
        except Exception:  # noqa: BLE001
            return False

    def get_stats(self) -> dict[str, Any]:
        """
        Return Redis keyspace statistics.

        Returns:
            Dict with ``available`` (bool) and ``cached_items`` (int).
        """
        if not self.is_available():
            return {"available": False, "cached_items": 0}
        try:
            assert self._client is not None
            info = self._client.info("keyspace")
            db_info = info.get("db0", {})
            return {
                "available": True,
                "cached_items": db_info.get("keys", 0) if isinstance(db_info, dict) else 0,
            }
        except Exception:  # noqa: BLE001
            return {"available": False, "cached_items": 0}
