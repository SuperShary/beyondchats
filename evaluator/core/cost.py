"""
Cost Calculator Module.

Tracks and calculates costs for:
- Token usage per evaluation
- API costs based on provider pricing
- Projected costs at scale
"""

from dataclasses import dataclass, field

from evaluator.config import Config


@dataclass
class CostMetrics:
    """Container for cost measurements."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    evaluator_breakdown: dict[str, dict] = field(default_factory=dict)


class CostCalculator:
    """Calculates API costs for evaluations."""
    
    def __init__(self, config: Config):
        """Initialize the cost calculator.
        
        Args:
            config: Configuration with pricing information
        """
        self.config = config
        self.metrics = CostMetrics()
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = CostMetrics()
    
    def add_usage(
        self, 
        evaluator_name: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        """Add token usage from an evaluator.
        
        Args:
            evaluator_name: Name of the evaluator
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens used
            
        Returns:
            Cost in USD for this usage
        """
        cost = self.config.calculate_cost(input_tokens, output_tokens)
        
        self.metrics.input_tokens += input_tokens
        self.metrics.output_tokens += output_tokens
        self.metrics.total_tokens += input_tokens + output_tokens
        self.metrics.estimated_cost_usd += cost
        
        # Track per-evaluator costs
        if evaluator_name not in self.metrics.evaluator_breakdown:
            self.metrics.evaluator_breakdown[evaluator_name] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0
            }
        
        self.metrics.evaluator_breakdown[evaluator_name]["input_tokens"] += input_tokens
        self.metrics.evaluator_breakdown[evaluator_name]["output_tokens"] += output_tokens
        self.metrics.evaluator_breakdown[evaluator_name]["cost_usd"] += cost
        
        return cost
    
    def get_total_tokens(self) -> int:
        """Get total tokens used.
        
        Returns:
            Total token count
        """
        return self.metrics.total_tokens
    
    def get_total_cost(self) -> float:
        """Get total cost in USD.
        
        Returns:
            Total cost
        """
        return self.metrics.estimated_cost_usd
    
    def get_breakdown(self) -> dict[str, dict]:
        """Get cost breakdown by evaluator.
        
        Returns:
            Dictionary mapping evaluator name to token/cost metrics
        """
        return self.metrics.evaluator_breakdown.copy()
    
    def estimate_daily_cost(self, conversations_per_day: int) -> dict:
        """Estimate daily costs at given volume.
        
        Args:
            conversations_per_day: Expected daily conversation volume
            
        Returns:
            Dictionary with cost projections
        """
        if self.metrics.total_tokens == 0:
            return {
                "daily_cost_usd": 0.0,
                "monthly_cost_usd": 0.0,
                "tokens_per_conversation": 0
            }
        
        # Current tracking is for one conversation
        cost_per_conversation = self.metrics.estimated_cost_usd
        tokens_per_conversation = self.metrics.total_tokens
        
        daily_cost = cost_per_conversation * conversations_per_day
        monthly_cost = daily_cost * 30
        
        return {
            "conversations_per_day": conversations_per_day,
            "cost_per_conversation_usd": round(cost_per_conversation, 6),
            "tokens_per_conversation": tokens_per_conversation,
            "daily_cost_usd": round(daily_cost, 2),
            "monthly_cost_usd": round(monthly_cost, 2),
            "with_10x_sampling": {
                "daily_cost_usd": round(daily_cost * 0.1, 2),
                "monthly_cost_usd": round(monthly_cost * 0.1, 2)
            }
        }
