"""
Latency Tracking Module.

Tracks evaluation performance metrics including:
- Per-evaluator latency
- Total pipeline latency
- Historical patterns
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator


@dataclass
class LatencyMetrics:
    """Container for latency measurements."""
    total_ms: float = 0.0
    evaluator_breakdown: dict[str, float] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    

class LatencyTracker:
    """Tracks latency across the evaluation pipeline."""
    
    def __init__(self):
        """Initialize the latency tracker."""
        self.metrics = LatencyMetrics()
        self._active_timers: dict[str, float] = {}
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = LatencyMetrics()
        self._active_timers.clear()
    
    @contextmanager
    def track(self, name: str) -> Generator[None, None, None]:
        """Context manager for tracking a named operation.
        
        Args:
            name: Name of the operation being tracked
            
        Yields:
            None - just tracks the time
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self.metrics.evaluator_breakdown[name] = elapsed_ms
            self.metrics.total_ms += elapsed_ms
    
    def start(self, name: str) -> None:
        """Start a named timer.
        
        Args:
            name: Name of the timer
        """
        self._active_timers[name] = time.perf_counter()
    
    def stop(self, name: str) -> float:
        """Stop a named timer and record the duration.
        
        Args:
            name: Name of the timer
            
        Returns:
            Duration in milliseconds
        """
        if name not in self._active_timers:
            return 0.0
        
        elapsed_ms = (time.perf_counter() - self._active_timers[name]) * 1000
        self.metrics.evaluator_breakdown[name] = elapsed_ms
        self.metrics.total_ms += elapsed_ms
        del self._active_timers[name]
        
        return elapsed_ms
    
    def get_total_ms(self) -> float:
        """Get total latency in milliseconds.
        
        Returns:
            Total latency
        """
        return self.metrics.total_ms
    
    def get_breakdown(self) -> dict[str, float]:
        """Get latency breakdown by evaluator.
        
        Returns:
            Dictionary mapping evaluator name to latency in ms
        """
        return self.metrics.evaluator_breakdown.copy()
    
    def get_elapsed_since_start(self) -> float:
        """Get elapsed time since tracker was created.
        
        Returns:
            Elapsed time in milliseconds
        """
        return (time.time() - self.metrics.start_time) * 1000
