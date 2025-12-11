"""
Relevance and Completeness Evaluator.

Evaluates whether AI responses:
- Directly address the user's question
- Provide complete information
- Use appropriate context
"""

import json
from typing import Any

from evaluator.core.base_evaluator import BaseEvaluator
from evaluator.models import ConversationTurn, ContextVector
from evaluator.utils.llm_client import LLMClient


RELEVANCE_PROMPT = """You are an expert evaluator assessing the quality of AI chatbot responses.

## Task
Evaluate the AI response for RELEVANCE and COMPLETENESS.

## Definitions
- **Relevance**: Does the response directly address the user's question or request?
- **Completeness**: Does the response provide all necessary information to fully answer the question?

## User Message
{user_message}

## AI Response
{ai_message}

## Available Context (what the AI had access to)
{context}

## Instructions
Rate the response on:
1. **Relevance Score** (0.0-1.0): How well does the response address the user's query?
   - 0.0-0.3: Irrelevant or off-topic
   - 0.4-0.6: Partially relevant but misses key aspects
   - 0.7-0.9: Mostly relevant with minor gaps
   - 1.0: Perfectly addresses the query

2. **Completeness Score** (0.0-1.0): How complete is the response?
   - 0.0-0.3: Major missing information
   - 0.4-0.6: Some important details missing
   - 0.7-0.9: Minor details missing
   - 1.0: Fully complete

## Response Format
Return ONLY a JSON object (no markdown):
{{
    "relevance_score": <float>,
    "completeness_score": <float>,
    "explanation": "<brief explanation of scores>"
}}"""


class RelevanceEvaluator(BaseEvaluator):
    """Evaluates relevance and completeness of AI responses."""
    
    def __init__(self, llm_client: LLMClient):
        """Initialize the relevance evaluator.
        
        Args:
            llm_client: LLM client for generating evaluations
        """
        super().__init__(name="relevance")
        self.llm_client = llm_client
    
    async def evaluate(
        self,
        ai_message: ConversationTurn,
        user_message: ConversationTurn,
        context_vectors: list[ContextVector],
        **kwargs
    ) -> dict[str, Any]:
        """Evaluate relevance and completeness.
        
        Args:
            ai_message: The AI response to evaluate
            user_message: The preceding user message
            context_vectors: Retrieved context documents
            
        Returns:
            Dictionary with relevance_score, completeness_score, and explanation
        """
        # Prepare context (truncated to fit token limits)
        truncated_context = self._truncate_context(context_vectors, max_tokens=3000)
        context_text = self._extract_context_text(truncated_context)
        
        # Build prompt
        prompt = RELEVANCE_PROMPT.format(
            user_message=user_message.message,
            ai_message=ai_message.message,
            context=context_text if context_text else "No context provided"
        )
        
        # Get LLM evaluation
        response, tokens_used = await self.llm_client.generate(prompt)
        self._tokens_used += tokens_used
        
        # Parse response
        try:
            # Handle potential markdown code blocks
            response_text = response.strip()
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            result = json.loads(response_text)
            return {
                "relevance_score": float(result.get("relevance_score", 0.5)),
                "completeness_score": float(result.get("completeness_score", 0.5)),
                "explanation": result.get("explanation", "")
            }
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback on parse error
            return {
                "relevance_score": 0.5,
                "completeness_score": 0.5,
                "explanation": f"Parse error: {str(e)}. Raw response: {response[:200]}"
            }
    
    async def evaluate_lightweight(
        self,
        ai_message: ConversationTurn,
        user_message: ConversationTurn,
        context_vectors: list[ContextVector],
    ) -> dict[str, Any]:
        """Lightweight evaluation using keyword matching (no LLM call).
        
        This is a cost-free alternative for high-volume scenarios.
        
        Args:
            ai_message: The AI response to evaluate
            user_message: The preceding user message
            context_vectors: Retrieved context documents
            
        Returns:
            Dictionary with estimated scores
        """
        user_words = set(user_message.message.lower().split())
        ai_words = set(ai_message.message.lower().split())
        
        # Remove common stopwords
        stopwords = {"i", "you", "the", "a", "an", "is", "are", "was", "were", 
                     "be", "been", "being", "have", "has", "had", "do", "does",
                     "did", "will", "would", "could", "should", "may", "might",
                     "to", "of", "in", "for", "on", "with", "at", "by", "from",
                     "as", "into", "through", "during", "before", "after", "and",
                     "but", "or", "if", "then", "else", "when", "where", "why",
                     "how", "what", "which", "who", "whom", "this", "that", "these",
                     "those", "am", "it", "its", "my", "your", "his", "her", "they",
                     "them", "their", "we", "us", "our", "can", "please", "thank",
                     "thanks", "yes", "no", "ok", "okay"}
        
        user_keywords = user_words - stopwords
        ai_keywords = ai_words - stopwords
        
        # Calculate overlap
        if not user_keywords:
            relevance_score = 0.7  # Neutral if no keywords
        else:
            overlap = len(user_keywords & ai_keywords)
            relevance_score = min(1.0, overlap / len(user_keywords) + 0.3)
        
        # Estimate completeness by response length relative to context
        context_text = self._extract_context_text(context_vectors)
        if len(context_text) > 0:
            coverage = len(ai_message.message) / max(len(context_text) / 10, 100)
            completeness_score = min(1.0, max(0.3, coverage))
        else:
            completeness_score = 0.5
        
        return {
            "relevance_score": round(relevance_score, 2),
            "completeness_score": round(completeness_score, 2),
            "explanation": "Lightweight keyword-based evaluation (no LLM call)"
        }
