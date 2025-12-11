"""
Pydantic data models for the evaluation pipeline.

Defines structured types for:
- Chat conversations and turns
- Context vectors from vector database
- Evaluation results and metrics
"""

from datetime import datetime
from typing import Optional, Union, List
from pydantic import BaseModel, Field


# ============================================================================
# Input Models - Chat Conversation
# ============================================================================

class ConversationTurn(BaseModel):
    """A single turn in the conversation."""
    turn: int
    sender_id: int
    role: str  # "User" or "AI/Chatbot"
    message: str
    created_at: datetime
    evaluation_note: Optional[str] = None  # Optional notes for evaluation


class ChatConversation(BaseModel):
    """Complete chat conversation with metadata."""
    chat_id: int
    user_id: int
    conversation_turns: List[ConversationTurn]


# ============================================================================
# Input Models - Context Vectors
# ============================================================================

class ContextVector(BaseModel):
    """A single context vector retrieved from the vector database."""
    id: int
    source_url: Optional[str] = None
    text: str
    tokens: int
    created_at: datetime
    source_type: Optional[int] = None
    updated_at: Optional[datetime] = None


class VectorInfo(BaseModel):
    """Score information for a vector."""
    score: float
    vector_id: Union[int, str]
    tokens_count: int


class Sources(BaseModel):
    """Source information for the response."""
    message_id: int
    vector_ids: List[Union[int, str]]
    vectors_info: List[VectorInfo]
    vectors_used: List[int]
    final_response: List[str]


class VectorDataContent(BaseModel):
    """Content within vector data response."""
    vector_data: List[ContextVector]
    sources: Sources


class VectorData(BaseModel):
    """Complete vector database response."""
    status: str
    status_code: int
    message: str
    data: VectorDataContent


# ============================================================================
# Output Models - Evaluation Results
# ============================================================================

class HallucinationClaim(BaseModel):
    """A single claim that was evaluated for hallucination."""
    claim: str
    verdict: str  # "SUPPORTED", "NOT_SUPPORTED", "PARTIALLY_SUPPORTED"
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)


class TurnEvaluation(BaseModel):
    """Evaluation results for a single conversation turn."""
    turn: int
    role: str
    message_preview: str = Field(max_length=100)  # First 100 chars
    
    # Relevance scores
    relevance_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    relevance_explanation: Optional[str] = None
    
    # Hallucination detection
    hallucinations: List[HallucinationClaim] = Field(default_factory=list)
    factual_accuracy_score: float = Field(ge=0.0, le=1.0)
    
    # Metrics
    evaluation_latency_ms: float
    tokens_used: int
    
    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
                "turn": 14,
                "role": "AI/Chatbot",
                "message_preview": "For Gopal Mansion, an air-conditioned room...",
                "relevance_score": 0.9,
                "completeness_score": 0.85,
                "hallucinations": [
                    {
                        "claim": "We offer subsidized rooms at our clinic",
                        "verdict": "NOT_SUPPORTED",
                        "explanation": "No mention of clinic-provided rooms in context",
                        "confidence": 0.95
                    }
                ],
                "factual_accuracy_score": 0.7,
                "evaluation_latency_ms": 450.5,
                "tokens_used": 1200
            }
        }


class OverallScores(BaseModel):
    """Aggregated scores across all turns."""
    average_relevance: float = Field(ge=0.0, le=1.0)
    average_completeness: float = Field(ge=0.0, le=1.0)
    average_factual_accuracy: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)  # % of turns with hallucinations
    total_hallucinations: int


class EvaluationMetrics(BaseModel):
    """Performance and cost metrics."""
    total_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    turns_evaluated: int
    ai_turns_evaluated: int


class EvaluationResult(BaseModel):
    """Complete evaluation result for a conversation."""
    chat_id: int
    user_id: int
    evaluation_timestamp: datetime
    
    overall_scores: OverallScores
    turn_evaluations: List[TurnEvaluation]
    metrics: EvaluationMetrics
    
    # Configuration used
    llm_provider: str
    model_used: str
    evaluators_used: List[str]
    
    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
                "chat_id": 78128,
                "evaluation_timestamp": "2024-12-12T10:30:00Z",
                "overall_scores": {
                    "average_relevance": 0.85,
                    "average_completeness": 0.82,
                    "average_factual_accuracy": 0.72,
                    "hallucination_rate": 0.08,
                    "total_hallucinations": 1
                }
            }
        }
