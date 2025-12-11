"""
Hallucination Detection Evaluator.

Detects factual errors by:
1. Extracting claims from AI response
2. Verifying each claim against context vectors
3. Flagging unsupported statements
"""

import json
from typing import Any

from evaluator.core.base_evaluator import BaseEvaluator
from evaluator.models import ConversationTurn, ContextVector, HallucinationClaim
from evaluator.utils.llm_client import LLMClient


HALLUCINATION_PROMPT = """You are an expert fact-checker evaluating AI chatbot responses for hallucinations.

## Definition
A **hallucination** is any factual claim in the AI response that:
1. Is NOT supported by the provided context
2. Contradicts the provided context
3. Contains made-up information (names, numbers, dates, etc.)

## User Question
{user_message}

## AI Response to Verify
{ai_message}

## Available Context (source of truth)
{context}

## Instructions
1. Extract all factual claims from the AI response
2. For each claim, check if it's supported by the context
3. Flag any claims that are NOT supported or contradicted

## Response Format
Return ONLY a JSON object (no markdown):
{{
    "claims": [
        {{
            "claim": "<the factual claim made>",
            "verdict": "SUPPORTED" | "NOT_SUPPORTED" | "PARTIALLY_SUPPORTED",
            "explanation": "<why this verdict>",
            "confidence": <0.0-1.0>
        }}
    ],
    "overall_accuracy": <0.0-1.0>,
    "summary": "<brief summary of findings>"
}}

If no factual claims, return:
{{
    "claims": [],
    "overall_accuracy": 1.0,
    "summary": "No factual claims to verify"
}}"""


class HallucinationEvaluator(BaseEvaluator):
    """Evaluates AI responses for hallucinations and factual errors."""
    
    def __init__(self, llm_client: LLMClient):
        """Initialize the hallucination evaluator.
        
        Args:
            llm_client: LLM client for generating evaluations
        """
        super().__init__(name="hallucination")
        self.llm_client = llm_client
    
    async def evaluate(
        self,
        ai_message: ConversationTurn,
        user_message: ConversationTurn,
        context_vectors: list[ContextVector],
        **kwargs
    ) -> dict[str, Any]:
        """Evaluate for hallucinations.
        
        Args:
            ai_message: The AI response to evaluate
            user_message: The preceding user message
            context_vectors: Retrieved context documents
            
        Returns:
            Dictionary with hallucinations list and accuracy score
        """
        # Prepare context
        truncated_context = self._truncate_context(context_vectors, max_tokens=4000)
        context_text = self._extract_context_text(truncated_context)
        
        # Build prompt
        prompt = HALLUCINATION_PROMPT.format(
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
            
            # Convert claims to HallucinationClaim objects
            hallucinations = []
            for claim_data in result.get("claims", []):
                if claim_data.get("verdict") != "SUPPORTED":
                    hallucinations.append(HallucinationClaim(
                        claim=claim_data.get("claim", ""),
                        verdict=claim_data.get("verdict", "UNKNOWN"),
                        explanation=claim_data.get("explanation", ""),
                        confidence=float(claim_data.get("confidence", 0.5))
                    ))
            
            return {
                "hallucinations": hallucinations,
                "factual_accuracy_score": float(result.get("overall_accuracy", 0.5)),
                "summary": result.get("summary", ""),
                "total_claims": len(result.get("claims", []))
            }
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback on parse error
            return {
                "hallucinations": [],
                "factual_accuracy_score": 0.5,
                "summary": f"Parse error: {str(e)}",
                "total_claims": 0
            }
    
    async def evaluate_lightweight(
        self,
        ai_message: ConversationTurn,
        user_message: ConversationTurn,
        context_vectors: list[ContextVector],
    ) -> dict[str, Any]:
        """Lightweight hallucination check using text matching (no LLM call).
        
        This checks if key phrases in the AI response appear in the context.
        Not as accurate as LLM-based but useful for initial filtering.
        
        Args:
            ai_message: The AI response to evaluate
            user_message: The preceding user message
            context_vectors: Retrieved context documents
            
        Returns:
            Dictionary with potential issues and confidence
        """
        context_text = self._extract_context_text(context_vectors).lower()
        ai_text = ai_message.message.lower()
        
        # Extract potential facts (numbers, proper nouns, specific claims)
        import re
        
        # Find numbers with context (prices, dates, percentages)
        number_patterns = re.findall(
            r'(?:rs\.?\s*)?[\d,]+(?:\.\d+)?(?:\s*(?:rupees?|rs|inr|usd|\$|%|percent))?',
            ai_text,
            re.IGNORECASE
        )
        
        suspicious_claims = []
        for pattern in number_patterns:
            if pattern.strip() and pattern.strip() not in context_text:
                # Check if the number appears in context at all
                numbers_only = re.findall(r'\d+', pattern)
                for num in numbers_only:
                    if len(num) > 2 and num not in context_text:  # Ignore small numbers
                        suspicious_claims.append(f"Number '{num}' not found in context")
        
        # Calculate suspicion score
        if not number_patterns:
            accuracy_score = 0.8  # Neutral if no verifiable claims
        else:
            verified = len(number_patterns) - len(suspicious_claims)
            accuracy_score = max(0.3, verified / len(number_patterns))
        
        return {
            "hallucinations": [],  # Can't generate detailed claims without LLM
            "factual_accuracy_score": round(accuracy_score, 2),
            "summary": f"Lightweight check: {len(suspicious_claims)} potential issues found",
            "suspicious_claims": suspicious_claims[:5],  # Top 5
            "total_claims": len(number_patterns)
        }
