"""
Abstract base class for all evaluators.

Provides common interface and utility methods.
"""

from abc import ABC, abstractmethod
from typing import Any

from evaluator.models import ConversationTurn, ContextVector


class BaseEvaluator(ABC):
    """Abstract base class for evaluators."""
    
    def __init__(self, name: str):
        """Initialize the evaluator.
        
        Args:
            name: Human-readable name for this evaluator
        """
        self.name = name
        self._tokens_used = 0
    
    @abstractmethod
    async def evaluate(
        self,
        ai_message: ConversationTurn,
        user_message: ConversationTurn,
        context_vectors: list[ContextVector],
        **kwargs
    ) -> dict[str, Any]:
        """Evaluate a single AI response.
        
        Args:
            ai_message: The AI response to evaluate
            user_message: The preceding user message
            context_vectors: Retrieved context documents
            **kwargs: Additional evaluator-specific parameters
            
        Returns:
            Dictionary containing evaluation results
        """
        pass
    
    @property
    def tokens_used(self) -> int:
        """Get total tokens used by this evaluator."""
        return self._tokens_used
    
    def reset_tokens(self) -> None:
        """Reset token counter."""
        self._tokens_used = 0
    
    def _extract_context_text(self, context_vectors: list[ContextVector]) -> str:
        """Combine context vectors into a single text block.
        
        Args:
            context_vectors: List of context vectors
            
        Returns:
            Combined text from all vectors
        """
        texts = []
        for i, cv in enumerate(context_vectors, 1):
            source = cv.source_url or "Unknown source"
            texts.append(f"[Source {i}] ({source}):\n{cv.text}")
        
        return "\n\n".join(texts)
    
    def _truncate_context(
        self, 
        context_vectors: list[ContextVector], 
        max_tokens: int = 4000
    ) -> list[ContextVector]:
        """Truncate context to fit within token limit.
        
        Args:
            context_vectors: List of context vectors
            max_tokens: Maximum tokens to include
            
        Returns:
            Truncated list of context vectors
        """
        total_tokens = 0
        selected = []
        
        for cv in context_vectors:
            if total_tokens + cv.tokens <= max_tokens:
                selected.append(cv)
                total_tokens += cv.tokens
            else:
                break
        
        return selected
