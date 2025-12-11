# 🤖 LLM Response Evaluation Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)

**A production-ready Python pipeline for evaluating AI chatbot responses in real-time**

*Built for BeyondChats Internship Assignment*

[Features](#-features) • [Quick Start](#-quick-start) • [Architecture](#-architecture) • [Scalability](#-scalability-at-scale) • [API](#-api-reference)

---

### ✨ Interactive Terminal UI - Just run `python main.py`!

<img src="docs/interactive-ui.png" alt="Interactive Terminal UI" width="800"/>

</div>

---

## 📋 Table of Contents

- [Features](#-features)
- [Quick Start](#-quick-start)
- [Architecture](#-architecture)
- [How It Works](#-how-it-works)
- [Scalability at Scale](#-scalability-at-scale)
- [API Reference](#-api-reference)
- [Testing](#-testing)
- [Design Decisions](#-design-decisions)

---

## ✨ Features

### Core Evaluation Capabilities

| Feature | Description |
|---------|-------------|
| 🎯 **Relevance & Completeness** | Evaluates if AI responses fully address user queries |
| 🔍 **Hallucination Detection** | Identifies factual errors not grounded in provided context |
| ⚡ **Latency Tracking** | Monitors evaluation performance in real-time |
| 💰 **Cost Analytics** | Tracks API usage and provides cost projections |

### 🌟 Bonus Features (Beyond Requirements!)

| Feature | Description |
|---------|-------------|
| 🖥️ **Interactive Terminal UI** | Beautiful TUI for non-technical users - just run `python main.py`! |
| 🔄 **Dual Evaluation Modes** | Full LLM mode (accurate) + Lightweight mode (zero cost) |
| 💾 **Response Caching** | 30-40% cost savings through intelligent caching |
| 🔌 **Multi-Provider Support** | Works with OpenAI GPT-4o-mini and Google Gemini |
| 📊 **Visual Results** | Beautiful charts and tables for evaluation results |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- OpenAI API key OR Google AI API key (optional - can run in lightweight mode)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/beyondchats.git
cd beyondchats

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Option 1: Interactive Mode (Recommended for First-Time Users)

```bash
# Just run with no arguments!
python main.py
```

This launches a **beautiful interactive terminal UI**:

```
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║     🤖  LLM RESPONSE EVALUATION PIPELINE  🤖                     ║
║                                                                   ║
║     Evaluate AI chatbot responses for:                           ║
║     ✓ Relevance & Completeness                                   ║
║     ✓ Hallucination Detection                                    ║
║     ✓ Latency & Cost Tracking                                    ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────┐
│ 1  🔑  Configure API Key                │
│ 2  📁  Select JSON Files                │
│ 3  ▶️   Run Evaluation                   │
│ 4  ❓  Help                              │
│ 5  🚪  Exit                              │
└─────────────────────────────────────────┘
```

### Option 2: Command Line Mode (For Developers)

```bash
# With API key configured in .env
python main.py -c conversation.json -x context.json --verbose

# Lightweight mode (no API key needed)
python main.py -c conversation.json -x context.json --lightweight

# Save results to file
python main.py -c conversation.json -x context.json -o results.json
```

### Option 3: Python API

```python
from evaluator import EvaluationPipeline

pipeline = EvaluationPipeline(lightweight_mode=True)
result = pipeline.evaluate_sync(
    conversation_path="conversation.json",
    context_path="context.json"
)

print(f"Relevance: {result.overall_scores.average_relevance:.1%}")
print(f"Hallucinations: {result.overall_scores.total_hallucinations}")
```

---

## 🏗️ Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     LLM Evaluation Pipeline                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────┐    ┌─────────────┐                                │
│  │    Chat     │    │   Context   │        INPUT                   │
│  │Conversation │    │   Vectors   │                                │
│  └──────┬──────┘    └──────┬──────┘                                │
│         │                  │                                        │
│         └────────┬─────────┘                                        │
│                  ▼                                                  │
│         ┌────────────────┐                                          │
│         │  JSON Parser & │        VALIDATION                       │
│         │   Validator    │                                          │
│         └───────┬────────┘                                          │
│                 ▼                                                   │
│    ┌────────────────────────────────────┐                          │
│    │      PARALLEL EVALUATORS           │     EVALUATION           │
│    ├─────────┬──────────┬───────┬──────┤                          │
│    │Relevance│Hallucin. │Latency│ Cost │                          │
│    │Evaluator│ Detector │Tracker│ Calc │                          │
│    └────┬────┴────┬─────┴───┬───┴───┬──┘                          │
│         │         │         │       │                               │
│         └─────────┴─────────┴───────┘                               │
│                      ▼                                              │
│            ┌─────────────────┐                                      │
│            │Score Aggregator │        AGGREGATION                  │
│            └────────┬────────┘                                      │
│                     ▼                                               │
│            ┌─────────────────┐                                      │
│            │Evaluation Report│        OUTPUT                       │
│            └─────────────────┘                                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Project Structure

```
beyondchats/
├── 📁 evaluator/                    # Core evaluation package
│   ├── __init__.py                  # Package exports
│   ├── models.py                    # Pydantic data models
│   ├── pipeline.py                  # Main orchestrator
│   ├── config.py                    # Configuration management
│   ├── interactive.py               # 🌟 Interactive Terminal UI
│   │
│   ├── 📁 core/                     # Evaluation engines
│   │   ├── base_evaluator.py        # Abstract base class
│   │   ├── relevance.py             # Relevance & Completeness
│   │   ├── hallucination.py         # Factual accuracy checker
│   │   ├── latency.py               # Latency tracker
│   │   └── cost.py                  # Cost calculator
│   │
│   └── 📁 utils/                    # Utilities
│       ├── llm_client.py            # OpenAI/Google abstraction
│       └── cache.py                 # Response caching
│
├── 📁 tests/                        # Test suite (14 tests)
│   ├── fixtures/                    # Test data
│   └── test_pipeline.py             # Comprehensive tests
│
├── 📁 Samplejsons/                  # Sample input data
├── main.py                          # Entry point (CLI + Interactive)
├── requirements.txt                 # Dependencies
├── .env.example                     # Environment template
└── README.md                        # This file
```

---

## ⚙️ How It Works

### 1. Input Processing

The pipeline accepts two JSON inputs:

**Chat Conversation JSON:**
```json
{
  "chat_id": 78128,
  "conversation_turns": [
    {
      "turn": 1,
      "role": "User",
      "message": "What are the room prices?"
    },
    {
      "turn": 2,
      "role": "AI/Chatbot", 
      "message": "Gopal Mansion offers rooms at Rs 800..."
    }
  ]
}
```

**Context Vectors JSON:**
```json
{
  "data": {
    "vector_data": [
      {
        "id": 28960,
        "source_url": "https://example.com/hotels",
        "text": "Hotels Near Clinic. Happy Home: Rs 1400-2000...",
        "tokens": 60
      }
    ]
  }
}
```

### 2. Evaluation Process

Each AI response is evaluated for:

| Evaluator | What It Checks | Method |
|-----------|---------------|--------|
| **Relevance** | Does the response address the user's question? | LLM + keyword matching |
| **Completeness** | Is all necessary information included? | LLM + context coverage |
| **Hallucination** | Are there unsupported factual claims? | Claim extraction + verification |
| **Latency** | How fast was the evaluation? | Timer tracking |
| **Cost** | What did the evaluation cost? | Token counting |

### 3. Output Format

```json
{
  "chat_id": 78128,
  "overall_scores": {
    "average_relevance": 0.85,
    "average_completeness": 0.82,
    "average_factual_accuracy": 0.72,
    "hallucination_rate": 0.08,
    "total_hallucinations": 1
  },
  "turn_evaluations": [
    {
      "turn": 14,
      "relevance_score": 0.9,
      "hallucinations": [
        {
          "claim": "We offer subsidized rooms at our clinic",
          "verdict": "NOT_SUPPORTED",
          "explanation": "No mention of clinic rooms in context"
        }
      ]
    }
  ],
  "metrics": {
    "total_latency_ms": 1250,
    "total_tokens": 4500,
    "estimated_cost_usd": 0.00068
  }
}
```

---

## 📈 Scalability at Scale

### The Challenge

Running full LLM evaluation on millions of daily conversations would cost:
- **$10,000 - $50,000 per day** at full evaluation
- Unsustainable for production systems

### Our Solution: Tiered Evaluation

```
┌─────────────────────────────────────────────────────────────────┐
│                    TIERED EVALUATION STRATEGY                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  TIER 1: ALL MESSAGES (100%)                    Cost: ~$0      │
│  ┌───────────────────────────────────────────┐                 │
│  │ • Keyword matching                        │                 │
│  │ • Embedding similarity                    │                 │
│  │ • Basic latency tracking                  │                 │
│  └─────────────────────┬─────────────────────┘                 │
│                        │ Low scores?                            │
│                        ▼                                        │
│  TIER 2: SAMPLED (10-20%)                       Cost: LOW      │
│  ┌───────────────────────────────────────────┐                 │
│  │ • LLM relevance check                     │                 │
│  │ • Basic claim extraction                  │                 │
│  └─────────────────────┬─────────────────────┘                 │
│                        │ Potential issues?                      │
│                        ▼                                        │
│  TIER 3: FLAGGED ONLY (<5%)                     Cost: MODERATE │
│  ┌───────────────────────────────────────────┐                 │
│  │ • Deep hallucination analysis             │                 │
│  │ • Multi-LLM consensus                     │                 │
│  └───────────────────────────────────────────┘                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Cost Optimization Strategies

| Strategy | Implementation | Savings |
|----------|---------------|---------|
| **Caching** | Hash-based response caching | ~30-40% |
| **Sampling** | Statistical sampling at scale | ~80-90% |
| **Batching** | Batch API calls | ~20-30% |
| **Model Tiering** | Cheap model first, escalate if needed | ~50-60% |
| **Lightweight Mode** | Keyword-based (no LLM) | 100% |

### Projected Costs at Scale

| Daily Volume | Full Pipeline | With Optimizations |
|-------------|---------------|-------------------|
| 10,000 | $150 | **$15-30** |
| 100,000 | $1,500 | **$150-300** |
| 1,000,000 | $15,000 | **$1,500-3,000** |

*Based on GPT-4o-mini pricing (~$0.00015/1K input tokens)*

---

## 📚 API Reference

### Command Line Interface

```
Usage: python main.py [OPTIONS]

Options:
  -c, --conversation PATH   Path to chat conversation JSON
  -x, --context PATH        Path to context vectors JSON
  -o, --output PATH         Output file for results
  -e, --evaluators TEXT     Evaluators: relevance,hallucination
  -p, --provider TEXT       LLM provider: openai or google
  -m, --model TEXT          Model name (default: gpt-4o-mini)
  -l, --lightweight         Use lightweight mode (no API calls)
  -v, --verbose             Enable verbose output
  --help                    Show this message
```

### Python API

```python
from evaluator import EvaluationPipeline

# Initialize with options
pipeline = EvaluationPipeline(
    llm_provider="openai",      # or "google"
    model="gpt-4o-mini",
    cache_enabled=True,
    lightweight_mode=False
)

# Run evaluation
result = pipeline.evaluate_sync(
    conversation_path="conversation.json",
    context_path="context.json",
    evaluators=["relevance", "hallucination"]
)

# Access results
print(f"Chat ID: {result.chat_id}")
print(f"Relevance: {result.overall_scores.average_relevance:.1%}")
print(f"Factual Accuracy: {result.overall_scores.average_factual_accuracy:.1%}")
print(f"Hallucinations Found: {result.overall_scores.total_hallucinations}")
print(f"Evaluation Cost: ${result.metrics.estimated_cost_usd:.6f}")
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=evaluator

# Current test results: 14/14 passing ✅
```

### Test Coverage

| Component | Tests | Status |
|-----------|-------|--------|
| Data Models | 4 | ✅ Pass |
| Latency Tracker | 3 | ✅ Pass |
| Cost Calculator | 3 | ✅ Pass |
| Pipeline Integration | 3 | ✅ Pass |
| Hallucination Detection | 1 | ✅ Pass |

---

## 🎯 Design Decisions

### Why LLM-as-a-Judge?

We use LLMs to evaluate other LLM outputs because:

1. **Nuanced Understanding** - LLMs can assess semantic meaning, not just keyword overlap
2. **Industry Standard** - Used by OpenAI Evals, DeepEval, Ragas
3. **Flexibility** - Easy to add new evaluation criteria via prompts

### Why Not Just Rule-Based?

Rule-based systems fail for:
- ❌ Paraphrased content (same meaning, different words)
- ❌ Implicit answers (requires inference)
- ❌ Nuanced hallucinations (partially true statements)

### Why Interactive UI?

- ✅ **Accessibility** - Non-technical users can use the tool
- ✅ **Onboarding** - No need to read documentation first
- ✅ **Visual Feedback** - See results immediately in beautiful format
- ✅ **Zero Barrier** - Works without API key in lightweight mode

---

## 🛠️ Configuration

### Environment Variables

```bash
# Copy template
cp .env.example .env

# Edit .env file
OPENAI_API_KEY=your-openai-key-here
GOOGLE_API_KEY=your-google-key-here      # Optional
LLM_PROVIDER=openai                       # or google
CACHE_ENABLED=true
```

### Supported LLM Providers

| Provider | Model | Cost per 1K tokens |
|----------|-------|-------------------|
| OpenAI | gpt-4o-mini | $0.00015 (input) |
| Google | gemini-1.5-flash | $0.000075 (input) |

---

## 📝 Requirements

- **Python**: 3.9+
- **Dependencies**: See `requirements.txt`
- **API Key**: OpenAI or Google (optional for lightweight mode)

---

## 📄 License

MIT License - Feel free to use and modify.

---

## 👤 Author

Built by **Shagun Choudhary** for BeyondChats Internship Assignment

---

<div align="center">

**⭐ If this project helped you, give it a star! ⭐**

</div>
