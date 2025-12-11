"""
Response Caching Module.

Provides caching for LLM responses to reduce API costs.
Uses a simple hash-based approach for cache keys.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Dict


@dataclass
class CacheEntry:
    """A cached response entry."""
    response: Any
    created_at: float
    hits: int = 0


class ResponseCache:
    """In-memory cache for LLM responses."""
    
    def __init__(self, ttl_hours: int = 24, max_size: int = 1000):
        """Initialize the cache.
        
        Args:
            ttl_hours: Time-to-live for cache entries in hours
            max_size: Maximum number of entries to store
        """
        self.ttl_seconds = ttl_hours * 3600
        self.max_size = max_size
        self._cache: Dict[str, CacheEntry] = {}
        self._hits = 0
        self._misses = 0
    
    def _generate_key(self, *args: Any) -> str:
        """Generate a cache key from arguments.
        
        Args:
            *args: Arguments to hash
            
        Returns:
            Hash string for cache key
        """
        content = json.dumps(args, sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def get(self, *args: Any) -> Optional[Any]:
        """Get a cached response.
        
        Args:
            *args: Arguments that were used for the original request
            
        Returns:
            Cached response or None if not found/expired
        """
        key = self._generate_key(*args)
        
        if key not in self._cache:
            self._misses += 1
            return None
        
        entry = self._cache[key]
        
        # Check if expired
        if time.time() - entry.created_at > self.ttl_seconds:
            del self._cache[key]
            self._misses += 1
            return None
        
        entry.hits += 1
        self._hits += 1
        return entry.response
    
    def set(self, response: Any, *args: Any) -> None:
        """Cache a response.
        
        Args:
            response: The response to cache
            *args: Arguments used for the request (for key generation)
        """
        # Evict oldest entries if at capacity
        if len(self._cache) >= self.max_size:
            self._evict_oldest()
        
        key = self._generate_key(*args)
        self._cache[key] = CacheEntry(
            response=response,
            created_at=time.time()
        )
    
    def _evict_oldest(self, count: int = 100) -> None:
        """Evict the oldest entries.
        
        Args:
            count: Number of entries to evict
        """
        if not self._cache:
            return
        
        # Sort by creation time and remove oldest
        sorted_keys = sorted(
            self._cache.keys(),
            key=lambda k: self._cache[k].created_at
        )
        
        for key in sorted_keys[:count]:
            del self._cache[key]
    
    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache stats
        """
        total_requests = self._hits + self._misses
        hit_rate = self._hits / total_requests if total_requests > 0 else 0.0
        
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 3),
            "estimated_savings_percent": round(hit_rate * 100, 1)
        }
