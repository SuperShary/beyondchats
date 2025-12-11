"""
Configuration management for the evaluation pipeline.

Handles environment variables, defaults, and validation.
"""

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class Config:
    """Configuration for the evaluation pipeline."""
    
    # LLM Provider settings
    llm_provider: Literal["openai", "google"] = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "openai")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    google_api_key: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", "")
    )
    
    # Model settings
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    google_model: str = field(
        default_factory=lambda: os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
    )
    
    # Cache settings
    cache_enabled: bool = field(
        default_factory=lambda: os.getenv("CACHE_ENABLED", "true").lower() == "true"
    )
    cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("CACHE_TTL_HOURS", "24"))
    )
    
    # Sampling settings (for scale)
    sampling_enabled: bool = field(
        default_factory=lambda: os.getenv("SAMPLING_ENABLED", "false").lower() == "true"
    )
    sampling_rate: float = field(
        default_factory=lambda: float(os.getenv("SAMPLING_RATE", "0.1"))
    )
    
    # Logging
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )
    
    # Cost tracking (per 1K tokens)
    openai_input_cost_per_1k: float = 0.00015  # GPT-4o-mini input
    openai_output_cost_per_1k: float = 0.0006   # GPT-4o-mini output
    google_input_cost_per_1k: float = 0.000075  # Gemini Flash input
    google_output_cost_per_1k: float = 0.0003   # Gemini Flash output
    
    def get_api_key(self) -> str:
        """Get the API key for the configured provider."""
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY not set. Please add it to your .env file."
                )
            return self.openai_api_key
        else:
            if not self.google_api_key:
                raise ValueError(
                    "GOOGLE_API_KEY not set. Please add it to your .env file."
                )
            return self.google_api_key
    
    def get_model(self) -> str:
        """Get the model name for the configured provider."""
        if self.llm_provider == "openai":
            return self.openai_model
        return self.google_model
    
    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate the cost for token usage."""
        if self.llm_provider == "openai":
            input_cost = (input_tokens / 1000) * self.openai_input_cost_per_1k
            output_cost = (output_tokens / 1000) * self.openai_output_cost_per_1k
        else:
            input_cost = (input_tokens / 1000) * self.google_input_cost_per_1k
            output_cost = (output_tokens / 1000) * self.google_output_cost_per_1k
        
        return input_cost + output_cost
    
    def validate(self) -> None:
        """Validate the configuration."""
        # Check that at least one API key is provided
        if not self.openai_api_key and not self.google_api_key:
            raise ValueError(
                "No API key configured. Please set either OPENAI_API_KEY or "
                "GOOGLE_API_KEY in your .env file."
            )
        
        # Validate sampling rate
        if not 0.0 <= self.sampling_rate <= 1.0:
            raise ValueError(
                f"SAMPLING_RATE must be between 0, 1. Got: {self.sampling_rate}"
            )
