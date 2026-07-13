import json
import logging
from typing import Dict, Optional

try:
    import redis
except ImportError:
    redis = None

logger = logging.getLogger(__name__)

class FeatureStore:
    """
    Cache for engineered features.
    
    Supports Redis behind a feature flag, with an in-memory dictionary fallback.
    Keys are strictly formatted as '{series_id}:{timestamp}'.
    """

    def __init__(self, use_redis: bool = False, redis_host: str = "localhost", redis_port: int = 6379):
        """
        Initializes the feature store.
        
        Args:
            use_redis: Feature flag to enable Redis backend.
            redis_host: Redis server hostname.
            redis_port: Redis server port.
        """
        self.use_redis = use_redis
        self._in_memory_store: Dict[str, str] = {}
        self.redis_client = None

        if self.use_redis:
            if redis is None:
                logger.warning("WARNING: Redis library is not installed. Falling back to IN-MEMORY mode.")
                self.use_redis = False
            else:
                try:
                    # socket_timeout ensures we don't hang indefinitely if Redis is down
                    self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True, socket_timeout=2.0)
                    self.redis_client.ping()
                    logger.info("Successfully connected to Redis feature store.")
                except redis.exceptions.RedisError as e:
                    # CRITICAL WARNING per CLAUDE.md Section 17 to prevent silent fallbacks masking outages
                    logger.warning(
                        f"CRITICAL WARNING: Redis is configured but unreachable. "
                        f"Error: {str(e)}. "
                        f"System has explicitly fallen back to IN-MEMORY mode. "
                        f"This could indicate a real outage in a real deployment."
                    )
                    self.use_redis = False
                    self.redis_client = None

    def _make_key(self, series_id: str, timestamp: str) -> str:
        """
        Constructs the key adhering strictly to {series_id}:{timestamp} pattern (CLAUDE.md Section 7).
        """
        return f"{series_id}:{timestamp}"

    def put(self, series_id: str, timestamp: str, features: Dict[str, float]) -> None:
        """
        Stores the features for a specific series_id and timestamp.
        
        Args:
            series_id: Identifier for the time series.
            timestamp: The ISO8601 timestamp string.
            features: Dictionary of engineered features.
        """
        key = self._make_key(series_id, timestamp)
        serialized_features = json.dumps(features)
        
        if self.use_redis and self.redis_client:
            try:
                self.redis_client.set(key, serialized_features)
            except redis.exceptions.RedisError as e:
                logger.error(f"Failed to write to Redis for key {key}: {e}")
                # Fallback to in-memory on write failure
                self._in_memory_store[key] = serialized_features
        else:
            self._in_memory_store[key] = serialized_features

    def get(self, series_id: str, timestamp: str) -> Optional[Dict[str, float]]:
        """
        Retrieves the features for a specific series_id and timestamp.
        
        Args:
            series_id: Identifier for the time series.
            timestamp: The ISO8601 timestamp string.
            
        Returns:
            Dictionary of engineered features if found, else None.
        """
        key = self._make_key(series_id, timestamp)
        
        serialized_features = None
        if self.use_redis and self.redis_client:
            try:
                serialized_features = self.redis_client.get(key)
            except redis.exceptions.RedisError as e:
                logger.error(f"Failed to read from Redis for key {key}: {e}")
                # Try fallback just in case
                serialized_features = self._in_memory_store.get(key)
        else:
            serialized_features = self._in_memory_store.get(key)
            
        if serialized_features is not None:
            return json.loads(serialized_features)
        return None
