import time
from typing import Dict, Optional
from app.utils.logging import logger
from app.utils.metrics import DUPLICATE_EVENTS


class DeduplicationManager:
    """
    Prevents duplicate parking events using cooldown window:
    (camera_id, direction, plate_number) -> last time the plate was confirmed.

    The window slides: every repeat read of the same plate on the same lane
    restarts it, so a car standing at the gate (or just past it) produces one
    event, not one every few seconds (each of which reopened the barrier). A
    new event comes only after the plate has been out of sight for the window.
    Supports in-memory TTL caching with automatic expiration, and optional Redis backend.
    """

    def __init__(self, cooldown_seconds: int = 10, redis_url: Optional[str] = None):
        self.cooldown_seconds = cooldown_seconds
        self.memory_cache: Dict[str, float] = {}
        self.redis_client = None

        if redis_url:
            try:
                import redis
                self.redis_client = redis.from_url(redis_url)
                logger.info(f"Connected to Redis for deduplication: {redis_url}")
            except Exception as e:
                logger.warning(f"Redis connection failed ({e}), falling back to in-memory deduplication")
                self.redis_client = None

    def _make_key(self, camera_id: str, direction: str, plate_number: str) -> str:
        return f"cooldown:{camera_id}:{direction.lower()}:{plate_number.upper()}"

    def is_duplicate(self, camera_id: str, direction: str, plate_number: str) -> bool:
        """
        Check if an event was emitted within the cooldown window.
        Returns True if duplicate (should be dropped).
        """
        key = self._make_key(camera_id, direction, plate_number)
        now = time.time()

        if self.redis_client:
            try:
                exists = self.redis_client.get(key)
                if exists:
                    self.redis_client.expire(key, self.cooldown_seconds)  # still in view: slide
                    DUPLICATE_EVENTS.labels(camera_id=camera_id).inc()
                    return True
                return False
            except Exception as e:
                logger.warning(f"Redis get error ({e}), checking in-memory cache")

        # In-memory check
        last_time = self.memory_cache.get(key)
        if last_time is not None:
            if now - last_time < self.cooldown_seconds:
                self.memory_cache[key] = now  # still in view: slide the window
                DUPLICATE_EVENTS.labels(camera_id=camera_id).inc()
                return True
            else:
                # Expired
                del self.memory_cache[key]

        return False

    def forget_camera(self, camera_id: str) -> None:
        """The lane is clear (no car in view): the next car - or the same one
        coming back to pay - is a new arrival."""
        prefix = f"cooldown:{camera_id}:"
        for k in [k for k in self.memory_cache if k.startswith(prefix)]:
            del self.memory_cache[k]
        if self.redis_client:
            try:
                for k in self.redis_client.scan_iter(prefix + "*"):
                    self.redis_client.delete(k)
            except Exception as e:
                logger.warning(f"Redis cleanup error: {e}")

    def forget(self, camera_id: str, direction: str, plate_number: str) -> None:
        """One plate on one lane is a new arrival again (its entry was
        cancelled: the car turned back and may come straight back)."""
        key = self._make_key(camera_id, direction, plate_number)
        self.memory_cache.pop(key, None)
        if self.redis_client:
            try:
                self.redis_client.delete(key)
            except Exception as e:
                logger.warning(f"Redis delete error: {e}")

    def record_event(self, camera_id: str, direction: str, plate_number: str) -> None:
        """
        Record that an event was emitted to trigger the cooldown timer.
        """
        key = self._make_key(camera_id, direction, plate_number)
        now = time.time()

        if self.redis_client:
            try:
                self.redis_client.setex(key, self.cooldown_seconds, "1")
            except Exception as e:
                logger.warning(f"Redis setex error: {e}")

        # Always update in-memory cache
        self.memory_cache[key] = now
        self._cleanup_expired(now)

    def _cleanup_expired(self, now: float) -> None:
        """Prune expired keys to avoid unbounded memory growth."""
        if len(self.memory_cache) > 500:
            expired = [
                k for k, t in self.memory_cache.items()
                if now - t >= self.cooldown_seconds
            ]
            for k in expired:
                del self.memory_cache[k]
