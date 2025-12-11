#!/usr/bin/env python3
"""
LLM Response Evaluation Pipeline - Entry Point

Usage:
    python main.py                                      # Launch interactive UI
    python main.py --conversation <path> --context <path>  # CLI mode
    python main.py --help                               # Show help
"""

import json
import sys
from pathlib import Path

import click

from evaluator import EvaluationPipeline
from evaluator.config import Config


def should_launch_interactive():
    """Check if we should launch interactive mode."""
    # If no arguments or only the script name, launch interactive
    if len(sys.argv) == 1:
        return True
    # If first arg is 'interactive' or '-i', launch interactive
    if len(sys.argv) >= 2 and sys.argv[1] in ['interactive', '-i', '--interactive']:
        return True
    return False


@click.command()
@click.option(
    "--conversation", "-c",
    required=True,
    type=click.Path(exists=True),
    help="Path to chat conversation JSON file"
)
@click.option(
    "--context", "-x",
    required=True,
    type=click.Path(exists=True),
    help="Path to context vectors JSON file"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output file for results (optional, prints to stdout if not specified)"
)
@click.option(
    "--evaluators", "-e",
    default="relevance,hallucination",
    help="Comma-separated list of evaluators to run (default: relevance,hallucination)"
)
@click.option(
    "--provider", "-p",
    type=click.Choice(["openai", "google"]),
    default=None,
    help="LLM provider to use (overrides .env setting)"
)
@click.option(
    "--model", "-m",
    default=None,
    help="Model name to use (overrides .env setting)"
)
@click.option(
    "--lightweight", "-l",
    is_flag=True,
    help="Use lightweight mode (no LLM calls, faster but less accurate)"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Enable verbose output"
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Disable response caching"
)
def main(
    conversation: str,
    context: str,
    output,  # type: Optional[str]
    evaluators: str,
    provider,  # type: Optional[str]
    model,  # type: Optional[str]
    lightweight: bool,
    verbose: bool,
    no_cache: bool,
):
    """
    Evaluate LLM responses for relevance, completeness, and hallucinations.

    This tool analyzes AI chatbot responses against context vectors to detect
    issues like hallucinations and measure response quality.

    Examples:

        # Basic evaluation
        python main.py -c conversation.json -x context.json

        # Save results to file
        python main.py -c conversation.json -x context.json -o results.json

        # Use Google Gemini instead of OpenAI
        python main.py -c conversation.json -x context.json -p google

        # Lightweight mode (no API calls)
        python main.py -c conversation.json -x context.json --lightweight
    """
    try:
        # Parse evaluators list
        evaluator_list = [e.strip() for e in evaluators.split(",") if e.strip()]

        if verbose:
            click.echo(f"📁 Loading conversation from: {conversation}")
            click.echo(f"📁 Loading context from: {context}")
            click.echo(f"🔧 Evaluators: {evaluator_list}")
            click.echo(f"🤖 Mode: {'Lightweight' if lightweight else 'Full LLM'}")

        # Check for API keys if not in lightweight mode
        if not lightweight:
            config = Config()
            if provider:
                config.llm_provider = provider

            try:
                config.get_api_key()
            except ValueError as e:
                click.echo(f"❌ Error: {e}", err=True)
                click.echo("\n💡 To fix this:", err=True)
                click.echo("   1. Copy .env.example to .env", err=True)
                click.echo("   2. Add your API key to .env", err=True)
                click.echo("   3. Or use --lightweight mode for testing", err=True)
                sys.exit(1)

        # Initialize pipeline
        pipeline = EvaluationPipeline(
            llm_provider=provider,
            model=model,
            cache_enabled=not no_cache,
            lightweight_mode=lightweight,
        )

        if verbose:
            click.echo("⏳ Running evaluation...")

        # Run evaluation
        result = pipeline.evaluate_sync(
            conversation_path=conversation,
            context_path=context,
            evaluators=evaluator_list,
        )

        # Convert to JSON
        result_json = result.model_dump_json(indent=2)

        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(result_json)
            click.echo(f"✅ Results saved to: {output}")
        else:
            click.echo(result_json)

        # Print summary if verbose
        if verbose:
            click.echo("\n" + "=" * 50)
            click.echo("📊 EVALUATION SUMMARY")
            click.echo("=" * 50)
            click.echo(f"Chat ID: {result.chat_id}")
            click.echo(f"AI Turns Evaluated: {result.metrics.ai_turns_evaluated}")
            click.echo(f"\n📈 Overall Scores:")
            click.echo(f"   Relevance: {result.overall_scores.average_relevance:.1%}")
            click.echo(f"   Completeness: {result.overall_scores.average_completeness:.1%}")
            click.echo(f"   Factual Accuracy: {result.overall_scores.average_factual_accuracy:.1%}")
            click.echo(f"   Hallucination Rate: {result.overall_scores.hallucination_rate:.1%}")
            click.echo(f"\n⚡ Performance:")
            click.echo(f"   Latency: {result.metrics.total_latency_ms:.0f}ms")
            click.echo(f"   Tokens Used: {result.metrics.total_tokens}")
            click.echo(f"   Estimated Cost: ${result.metrics.estimated_cost_usd:.6f}")

            if result.overall_scores.total_hallucinations > 0:
                click.echo(f"\n⚠️  Found {result.overall_scores.total_hallucinations} hallucination(s)!")
                for turn_eval in result.turn_evaluations:
                    for h in turn_eval.hallucinations:
                        click.echo(f"   Turn {turn_eval.turn}: {h.claim[:80]}...")

    except FileNotFoundError as e:
        click.echo(f"❌ File not found: {e}", err=True)
        sys.exit(1)
    except json.JSONDecodeError as e:
        click.echo(f"❌ Invalid JSON: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if should_launch_interactive():
        try:
            from evaluator.interactive import launch_interactive_ui
            launch_interactive_ui()
        except ImportError as e:
            print("Error: Could not launch interactive UI.")
            print(f"Missing dependency: {e}")
            print("\nInstall required packages with:")
            print("  pip install rich")
            print("\nOr use CLI mode with:")
            print("  python main.py --help")
            sys.exit(1)
    else:
        main()
