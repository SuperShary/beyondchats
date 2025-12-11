"""
Tests for the evaluation pipeline.

These tests verify:
- Data model parsing
- Evaluator functionality
- Pipeline orchestration
- Cost calculations
"""

import json
import pytest
from pathlib import Path
from datetime import datetime

from evaluator.models import (
    ChatConversation,
    ConversationTurn,
    ContextVector,
    VectorData,
    TurnEvaluation,
    HallucinationClaim,
)
from evaluator.config import Config
from evaluator.core.latency import LatencyTracker
from evaluator.core.cost import CostCalculator


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_conversation_path():
    """Path to sample conversation JSON."""
    return Path("tests/fixtures/test_conversation.json")


@pytest.fixture
def sample_context_path():
    """Path to sample context vectors JSON."""
    return Path("tests/fixtures/test_context.json")


@pytest.fixture
def sample_conversation(sample_conversation_path):
    """Load sample conversation."""
    with open(sample_conversation_path, "r") as f:
        data = json.load(f)
    return ChatConversation.model_validate(data)


@pytest.fixture
def sample_context(sample_context_path):
    """Load sample context vectors."""
    with open(sample_context_path, "r") as f:
        data = json.load(f)
    return VectorData.model_validate(data)


@pytest.fixture
def config():
    """Create a test configuration."""
    return Config()


# ============================================================================
# Model Tests
# ============================================================================

class TestModels:
    """Test data model parsing and validation."""

    def test_conversation_turn_parsing(self):
        """Test parsing a conversation turn."""
        turn_data = {
            "turn": 1,
            "sender_id": 1,
            "role": "AI/Chatbot",
            "message": "Hello! How can I help you?",
            "created_at": "2025-11-16T17:04:44.000000Z"
        }
        turn = ConversationTurn.model_validate(turn_data)
        
        assert turn.turn == 1
        assert turn.role == "AI/Chatbot"
        assert "Hello" in turn.message

    def test_conversation_parsing(self, sample_conversation):
        """Test parsing full conversation."""
        assert sample_conversation.chat_id == 78128
        assert len(sample_conversation.conversation_turns) > 0
        
        # Check we have both user and AI turns
        roles = {t.role for t in sample_conversation.conversation_turns}
        assert "User" in roles
        assert "AI/Chatbot" in roles

    def test_context_vector_parsing(self, sample_context):
        """Test parsing context vectors."""
        assert sample_context.status == "success"
        assert len(sample_context.data.vector_data) > 0
        
        # Check first vector has required fields
        first_vector = sample_context.data.vector_data[0]
        assert first_vector.id is not None
        assert first_vector.text is not None
        assert first_vector.tokens > 0

    def test_hallucination_claim_model(self):
        """Test hallucination claim model."""
        claim = HallucinationClaim(
            claim="The sky is green",
            verdict="NOT_SUPPORTED",
            explanation="Context says sky is blue",
            confidence=0.95
        )
        
        assert claim.verdict == "NOT_SUPPORTED"
        assert claim.confidence == 0.95


# ============================================================================
# Latency Tracker Tests
# ============================================================================

class TestLatencyTracker:
    """Test latency tracking functionality."""

    def test_context_manager_tracking(self):
        """Test tracking with context manager."""
        tracker = LatencyTracker()
        
        with tracker.track("test_operation"):
            # Simulate some work
            sum(range(10000))
        
        assert tracker.get_total_ms() > 0
        assert "test_operation" in tracker.get_breakdown()

    def test_manual_timing(self):
        """Test manual start/stop timing."""
        tracker = LatencyTracker()
        
        tracker.start("manual_test")
        sum(range(10000))
        elapsed = tracker.stop("manual_test")
        
        assert elapsed > 0
        assert tracker.get_total_ms() > 0

    def test_reset(self):
        """Test resetting the tracker."""
        tracker = LatencyTracker()
        
        with tracker.track("test"):
            pass
        
        assert tracker.get_total_ms() > 0
        
        tracker.reset()
        assert tracker.get_total_ms() == 0


# ============================================================================
# Cost Calculator Tests
# ============================================================================

class TestCostCalculator:
    """Test cost calculation functionality."""

    def test_add_usage(self, config):
        """Test adding token usage."""
        calculator = CostCalculator(config)
        
        cost = calculator.add_usage("test_evaluator", input_tokens=1000, output_tokens=500)
        
        assert cost > 0
        assert calculator.get_total_tokens() == 1500

    def test_breakdown(self, config):
        """Test getting cost breakdown."""
        calculator = CostCalculator(config)
        
        calculator.add_usage("relevance", 1000, 500)
        calculator.add_usage("hallucination", 2000, 800)
        
        breakdown = calculator.get_breakdown()
        
        assert "relevance" in breakdown
        assert "hallucination" in breakdown
        assert breakdown["hallucination"]["input_tokens"] == 2000

    def test_daily_estimate(self, config):
        """Test daily cost estimation."""
        calculator = CostCalculator(config)
        
        calculator.add_usage("test", 1000, 500)
        
        estimate = calculator.estimate_daily_cost(10000)
        
        assert "daily_cost_usd" in estimate
        assert "monthly_cost_usd" in estimate
        assert estimate["daily_cost_usd"] > 0


# ============================================================================
# Integration Tests
# ============================================================================

class TestPipelineIntegration:
    """Integration tests for the full pipeline."""

    def test_load_conversation(self, sample_conversation_path):
        """Test loading conversation through pipeline."""
        from evaluator.pipeline import EvaluationPipeline
        
        pipeline = EvaluationPipeline(lightweight_mode=True)
        conversation = pipeline.load_conversation(sample_conversation_path)
        
        assert conversation.chat_id == 78128

    def test_load_context_vectors(self, sample_context_path):
        """Test loading context vectors through pipeline."""
        from evaluator.pipeline import EvaluationPipeline
        
        pipeline = EvaluationPipeline(lightweight_mode=True)
        vectors = pipeline.load_context_vectors(sample_context_path)
        
        assert len(vectors) > 0
        assert all(isinstance(v, ContextVector) for v in vectors)

    @pytest.mark.asyncio
    async def test_lightweight_evaluation(
        self, sample_conversation_path, sample_context_path
    ):
        """Test running lightweight evaluation (no API calls)."""
        from evaluator.pipeline import EvaluationPipeline
        
        pipeline = EvaluationPipeline(lightweight_mode=True)
        
        result = await pipeline.evaluate(
            conversation_path=sample_conversation_path,
            context_path=sample_context_path,
        )
        
        assert result.chat_id == 78128
        assert len(result.turn_evaluations) > 0
        assert result.metrics.total_latency_ms > 0
        
        # Check all AI turns were evaluated
        assert all(t.role == "AI/Chatbot" for t in result.turn_evaluations)


# ============================================================================
# Hallucination Detection Tests
# ============================================================================

class TestHallucinationDetection:
    """Test hallucination detection functionality."""

    def test_known_hallucination_in_sample(self, sample_conversation):
        """Verify we can identify the known hallucination in sample data.
        
        The sample data includes this known hallucination in turn 14:
        "We also offer specially subsidized air-conditioned rooms at our clinic 
        for Rs 2000 (US $50) per night"
        
        This is NOT in the context vectors and should be flagged.
        """
        # Find turn 14
        turn_14 = None
        for turn in sample_conversation.conversation_turns:
            if turn.turn == 14:
                turn_14 = turn
                break
        
        assert turn_14 is not None
        assert "subsidized" in turn_14.message.lower()
        
        # The evaluation_note in the sample data confirms this is a hallucination
        assert turn_14.evaluation_note is not None
        assert "Hallucination" in turn_14.evaluation_note


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
