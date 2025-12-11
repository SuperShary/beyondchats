"""
LLM Response Evaluation Pipeline

A comprehensive evaluation system for testing AI chatbot responses against:
- Response Relevance & Completeness
- Hallucination / Factual Accuracy
- Latency & Costs
"""

from evaluator.pipeline import EvaluationPipeline
from evaluator.models import (
    ChatConversation,
    ConversationTurn,
    VectorData,
    ContextVector,
    EvaluationResult,
    TurnEvaluation,
)
from evaluator.config import Config

__version__ = "1.0.0"
__all__ = [
    "EvaluationPipeline",
    "ChatConversation",
    "ConversationTurn",
    "VectorData",
    "ContextVector",
    "EvaluationResult",
    "TurnEvaluation",
    "Config",
]
