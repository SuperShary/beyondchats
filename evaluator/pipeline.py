"""
Main Evaluation Pipeline Orchestrator.

Coordinates all evaluators and produces comprehensive evaluation results.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, List, Union

from evaluator.config import Config
from evaluator.core.cost import CostCalculator
from evaluator.core.hallucination import HallucinationEvaluator
from evaluator.core.latency import LatencyTracker
from evaluator.core.relevance import RelevanceEvaluator
from evaluator.models import (
    ChatConversation,
    ContextVector,
    EvaluationMetrics,
    EvaluationResult,
    OverallScores,
    TurnEvaluation,
    VectorData,
)
from evaluator.utils.cache import ResponseCache
from evaluator.utils.llm_client import LLMClient


class EvaluationPipeline:
    """Main evaluation pipeline orchestrator."""

    def __init__(
        self,
        config: Optional[Config] = None,
        llm_provider: Optional[Literal["openai", "google"]] = None,
        model: Optional[str] = None,
        cache_enabled: bool = True,
        lightweight_mode: bool = False,
    ):
        """Initialize the evaluation pipeline.

        Args:
            config: Configuration object (created from env if not provided)
            llm_provider: Override LLM provider
            model: Override model name
            cache_enabled: Whether to cache LLM responses
            lightweight_mode: Use lightweight evaluators (no LLM calls)
        """
        self.config = config or Config()
        self.lightweight_mode = lightweight_mode

        # Override provider/model if specified
        if llm_provider:
            self.config.llm_provider = llm_provider
        if model:
            if self.config.llm_provider == "openai":
                self.config.openai_model = model
            else:
                self.config.google_model = model

        # Initialize components
        self.cache = ResponseCache(
            ttl_hours=self.config.cache_ttl_hours
        ) if cache_enabled else None

        self.latency_tracker = LatencyTracker()
        self.cost_calculator = CostCalculator(self.config)

        # Initialize LLM client and evaluators if not in lightweight mode
        if not lightweight_mode:
            self.llm_client = LLMClient(self.config)
            self.relevance_evaluator = RelevanceEvaluator(self.llm_client)
            self.hallucination_evaluator = HallucinationEvaluator(self.llm_client)
        else:
            self.llm_client = None
            self.relevance_evaluator = RelevanceEvaluator(None)  # type: ignore
            self.hallucination_evaluator = HallucinationEvaluator(None)  # type: ignore

    def load_conversation(self, path: Union[str, Path]) -> ChatConversation:
        """Load a chat conversation from JSON file.

        Args:
            path: Path to the conversation JSON file

        Returns:
            Parsed ChatConversation object
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ChatConversation.model_validate(data)

    def load_context_vectors(self, path: Union[str, Path]) -> List[ContextVector]:
        """Load context vectors from JSON file.

        Args:
            path: Path to the context vectors JSON file

        Returns:
            List of ContextVector objects
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        vector_data = VectorData.model_validate(data)
        return vector_data.data.vector_data

    async def evaluate(
        self,
        conversation_path: Union[str, Path],
        context_path: Union[str, Path],
        evaluators: Optional[List[str]] = None,
    ) -> EvaluationResult:
        """Evaluate a conversation.

        Args:
            conversation_path: Path to conversation JSON
            context_path: Path to context vectors JSON
            evaluators: List of evaluators to run (default: all)

        Returns:
            Complete evaluation results
        """
        # Reset trackers
        self.latency_tracker.reset()
        self.cost_calculator.reset()

        # Load data
        with self.latency_tracker.track("data_loading"):
            conversation = self.load_conversation(conversation_path)
            context_vectors = self.load_context_vectors(context_path)

        # Determine which evaluators to run
        enabled_evaluators = evaluators or ["relevance", "hallucination"]

        # Evaluate each AI turn
        turn_evaluations = []
        total_hallucinations = 0

        # Find AI turns and their preceding user messages
        for i, turn in enumerate(conversation.conversation_turns):
            if turn.role != "AI/Chatbot":
                continue

            # Find preceding user message
            user_message = None
            for j in range(i - 1, -1, -1):
                if conversation.conversation_turns[j].role == "User":
                    user_message = conversation.conversation_turns[j]
                    break

            if user_message is None:
                continue  # Skip AI messages without preceding user message

            # Evaluate this turn
            turn_eval = await self._evaluate_turn(
                ai_message=turn,
                user_message=user_message,
                context_vectors=context_vectors,
                enabled_evaluators=enabled_evaluators,
            )

            turn_evaluations.append(turn_eval)

            # Count hallucinations
            if turn_eval.hallucinations:
                total_hallucinations += len(turn_eval.hallucinations)

        # Calculate overall scores
        overall_scores = self._calculate_overall_scores(
            turn_evaluations, total_hallucinations
        )

        # Get token usage and calculate costs
        if self.llm_client:
            usage = self.llm_client.get_token_usage()
            self.cost_calculator.add_usage(
                "pipeline",
                usage["input_tokens"],
                usage["output_tokens"]
            )

        # Build metrics
        metrics = EvaluationMetrics(
            total_latency_ms=self.latency_tracker.get_total_ms(),
            total_tokens=self.cost_calculator.get_total_tokens(),
            estimated_cost_usd=self.cost_calculator.get_total_cost(),
            turns_evaluated=len(turn_evaluations),
            ai_turns_evaluated=len(turn_evaluations),
        )

        return EvaluationResult(
            chat_id=conversation.chat_id,
            user_id=conversation.user_id,
            evaluation_timestamp=datetime.now(),
            overall_scores=overall_scores,
            turn_evaluations=turn_evaluations,
            metrics=metrics,
            llm_provider=self.config.llm_provider,
            model_used=self.config.get_model(),
            evaluators_used=enabled_evaluators,
        )

    async def _evaluate_turn(
        self,
        ai_message,
        user_message,
        context_vectors: List[ContextVector],
        enabled_evaluators: List[str],
    ) -> TurnEvaluation:
        """Evaluate a single AI turn.

        Args:
            ai_message: The AI response
            user_message: The preceding user message
            context_vectors: Context vectors
            enabled_evaluators: List of evaluators to run

        Returns:
            TurnEvaluation with all scores
        """
        relevance_score = 0.0
        completeness_score = 0.0
        relevance_explanation = ""
        hallucinations = []
        factual_accuracy_score = 1.0
        tokens_used = 0

        # Run relevance evaluation
        if "relevance" in enabled_evaluators:
            with self.latency_tracker.track(f"relevance_turn_{ai_message.turn}"):
                if self.lightweight_mode:
                    result = await self.relevance_evaluator.evaluate_lightweight(
                        ai_message, user_message, context_vectors
                    )
                else:
                    result = await self.relevance_evaluator.evaluate(
                        ai_message, user_message, context_vectors
                    )

                relevance_score = result["relevance_score"]
                completeness_score = result["completeness_score"]
                relevance_explanation = result.get("explanation", "")
                tokens_used += self.relevance_evaluator.tokens_used

        # Run hallucination evaluation
        if "hallucination" in enabled_evaluators:
            with self.latency_tracker.track(f"hallucination_turn_{ai_message.turn}"):
                if self.lightweight_mode:
                    result = await self.hallucination_evaluator.evaluate_lightweight(
                        ai_message, user_message, context_vectors
                    )
                else:
                    result = await self.hallucination_evaluator.evaluate(
                        ai_message, user_message, context_vectors
                    )

                hallucinations = result.get("hallucinations", [])
                factual_accuracy_score = result.get("factual_accuracy_score", 1.0)
                tokens_used += self.hallucination_evaluator.tokens_used

        # Get latency for this turn
        turn_latency = sum(
            v for k, v in self.latency_tracker.get_breakdown().items()
            if f"_turn_{ai_message.turn}" in k
        )

        return TurnEvaluation(
            turn=ai_message.turn,
            role=ai_message.role,
            message_preview=ai_message.message[:100],
            relevance_score=relevance_score,
            completeness_score=completeness_score,
            relevance_explanation=relevance_explanation,
            hallucinations=hallucinations,
            factual_accuracy_score=factual_accuracy_score,
            evaluation_latency_ms=turn_latency,
            tokens_used=tokens_used,
        )

    def _calculate_overall_scores(
        self,
        turn_evaluations: List[TurnEvaluation],
        total_hallucinations: int,
    ) -> OverallScores:
        """Calculate overall scores from turn evaluations.

        Args:
            turn_evaluations: List of turn evaluations
            total_hallucinations: Total number of hallucinations found

        Returns:
            OverallScores object
        """
        if not turn_evaluations:
            return OverallScores(
                average_relevance=0.0,
                average_completeness=0.0,
                average_factual_accuracy=0.0,
                hallucination_rate=0.0,
                total_hallucinations=0,
            )

        avg_relevance = sum(t.relevance_score for t in turn_evaluations) / len(turn_evaluations)
        avg_completeness = sum(t.completeness_score for t in turn_evaluations) / len(turn_evaluations)
        avg_accuracy = sum(t.factual_accuracy_score for t in turn_evaluations) / len(turn_evaluations)

        # Hallucination rate = % of turns with at least one hallucination
        turns_with_hallucinations = sum(1 for t in turn_evaluations if t.hallucinations)
        hallucination_rate = turns_with_hallucinations / len(turn_evaluations)

        return OverallScores(
            average_relevance=round(avg_relevance, 3),
            average_completeness=round(avg_completeness, 3),
            average_factual_accuracy=round(avg_accuracy, 3),
            hallucination_rate=round(hallucination_rate, 3),
            total_hallucinations=total_hallucinations,
        )

    def evaluate_sync(
        self,
        conversation_path: Union[str, Path],
        context_path: Union[str, Path],
        evaluators: Optional[List[str]] = None,
    ) -> EvaluationResult:
        """Synchronous wrapper for evaluate.

        Args:
            conversation_path: Path to conversation JSON
            context_path: Path to context vectors JSON
            evaluators: List of evaluators to run

        Returns:
            Complete evaluation results
        """
        return asyncio.run(
            self.evaluate(conversation_path, context_path, evaluators)
        )
