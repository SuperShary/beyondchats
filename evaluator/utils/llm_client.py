"""
LLM Client Abstraction.

Provides a unified interface for different LLM providers:
- OpenAI (GPT-4o-mini, GPT-4)
- Google (Gemini 1.5 Flash, Gemini 1.5 Pro)
"""

import asyncio
from typing import Literal, Optional, Tuple, Dict

from tenacity import retry, stop_after_attempt, wait_exponential

from evaluator.config import Config


class LLMClient:
    """Unified LLM client supporting multiple providers."""
    
    def __init__(
        self,
        config: Config,
        provider: Optional[Literal["openai", "google"]] = None,
        model: Optional[str] = None
    ):
        """Initialize the LLM client.
        
        Args:
            config: Configuration object
            provider: Override provider from config (optional)
            model: Override model from config (optional)
        """
        self.config = config
        self.provider = provider or config.llm_provider
        self.model = model or config.get_model()
        
        self._client = None
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize the appropriate client based on provider."""
        if self.provider == "openai":
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(api_key=self.config.openai_api_key)
            except ImportError:
                raise ImportError(
                    "OpenAI package not installed. Run: pip install openai"
                )
        else:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.config.google_api_key)
                self._client = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError(
                    "Google AI package not installed. Run: pip install google-generativeai"
                )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> Tuple[str, int]:
        """Generate a response from the LLM.
        
        Args:
            prompt: The prompt to send
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum tokens in response
            
        Returns:
            Tuple of (response_text, total_tokens_used)
        """
        if self.provider == "openai":
            return await self._generate_openai(prompt, temperature, max_tokens)
        else:
            return await self._generate_google(prompt, temperature, max_tokens)
    
    async def _generate_openai(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int
    ) -> Tuple[str, int]:
        """Generate using OpenAI API.
        
        Args:
            prompt: The prompt to send
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Tuple of (response_text, total_tokens_used)
        """
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an AI evaluation assistant. Always respond with valid JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"}
        )
        
        text = response.choices[0].message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        
        return text, input_tokens + output_tokens
    
    async def _generate_google(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int
    ) -> Tuple[str, int]:
        """Generate using Google Gemini API.
        
        Args:
            prompt: The prompt to send
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Tuple of (response_text, total_tokens_used)
        """
        import google.generativeai as genai
        
        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json"
        )
        
        # Run in executor since google-generativeai doesn't have native async
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._client.generate_content(
                prompt,
                generation_config=generation_config
            )
        )
        
        text = response.text if response.text else ""
        
        # Estimate tokens (Gemini doesn't always provide exact counts)
        input_tokens = len(prompt.split()) * 1.3  # Rough estimate
        output_tokens = len(text.split()) * 1.3
        
        self._total_input_tokens += int(input_tokens)
        self._total_output_tokens += int(output_tokens)
        
        return text, int(input_tokens + output_tokens)
    
    def get_token_usage(self) -> Dict[str, int]:
        """Get total token usage.
        
        Returns:
            Dictionary with input, output, and total tokens
        """
        return {
            "input_tokens": self._total_input_tokens,
            "output_tokens": self._total_output_tokens,
            "total_tokens": self._total_input_tokens + self._total_output_tokens
        }
    
    def reset_token_usage(self) -> None:
        """Reset token counters."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0
