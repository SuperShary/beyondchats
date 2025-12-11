"""
Interactive Terminal UI for the LLM Evaluation Pipeline.

Provides a beautiful, user-friendly interface for:
- Configuring API keys
- Selecting JSON files
- Running evaluations
- Viewing results
"""

import os
import sys
from pathlib import Path
from typing import Optional, List, Tuple

# Ensure the project root is in the Python path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt, Confirm
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.markdown import Markdown
    from rich.text import Text
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class InteractiveUI:
    """Interactive terminal UI for the evaluation pipeline."""
    
    def __init__(self):
        """Initialize the UI."""
        if not RICH_AVAILABLE:
            print("Error: 'rich' library not installed.")
            print("Install it with: pip install rich")
            sys.exit(1)
        
        self.console = Console()
        self.api_key = None
        self.provider = "openai"
        self.conversation_path = None
        self.context_path = None
        self.lightweight_mode = False
    
    def run(self):
        """Run the interactive UI."""
        self._show_welcome()
        
        while True:
            choice = self._show_main_menu()
            
            if choice == "1":
                self._configure_api_key()
            elif choice == "2":
                self._select_files()
            elif choice == "3":
                self._run_evaluation()
            elif choice == "4":
                self._show_help()
            elif choice == "5" or choice.lower() == "q":
                self._show_goodbye()
                break
            else:
                self.console.print("[red]Invalid choice. Please try again.[/red]")
    
    def _show_welcome(self):
        """Display welcome banner."""
        self.console.clear()
        
        banner = """
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║     🤖  LLM RESPONSE EVALUATION PIPELINE  🤖                     ║
║                                                                   ║
║     Evaluate AI chatbot responses for:                           ║
║     ✓ Relevance & Completeness                                   ║
║     ✓ Hallucination Detection                                    ║
║     ✓ Latency & Cost Tracking                                    ║
║                                                                   ║
║                        Built for BeyondChats                      ║
╚═══════════════════════════════════════════════════════════════════╝
        """
        
        self.console.print(Panel(
            Text(banner, style="bold cyan", justify="center"),
            border_style="bright_blue",
            box=box.DOUBLE
        ))
        self.console.print()
    
    def _show_main_menu(self) -> str:
        """Display main menu and get user choice."""
        # Show current configuration status
        self._show_status()
        
        menu = Table(show_header=False, box=box.ROUNDED, border_style="blue")
        menu.add_column("Option", style="bold yellow", width=5)
        menu.add_column("Description", style="white")
        
        menu.add_row("1", "🔑  Configure API Key")
        menu.add_row("2", "📁  Select JSON Files")
        menu.add_row("3", "▶️   Run Evaluation")
        menu.add_row("4", "❓  Help")
        menu.add_row("5", "🚪  Exit (or 'q')")
        
        self.console.print(Panel(menu, title="[bold white]Main Menu[/bold white]", border_style="blue"))
        
        return Prompt.ask("\n[bold cyan]Enter your choice[/bold cyan]", default="3")
    
    def _show_status(self):
        """Display current configuration status."""
        status = Table(show_header=True, header_style="bold magenta", box=box.SIMPLE)
        status.add_column("Setting", style="dim")
        status.add_column("Status", style="white")
        
        # API Key status
        if self.api_key:
            api_status = f"[green]✓ Set ({self.provider.upper()})[/green]"
        elif os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            api_status = "[green]✓ From .env file[/green]"
        else:
            api_status = "[yellow]⚠ Not set (will use lightweight mode)[/yellow]"
        status.add_row("API Key", api_status)
        
        # Conversation file
        if self.conversation_path and Path(self.conversation_path).exists():
            status.add_row("Conversation", f"[green]✓ {Path(self.conversation_path).name}[/green]")
        else:
            status.add_row("Conversation", "[red]✗ Not selected[/red]")
        
        # Context file
        if self.context_path and Path(self.context_path).exists():
            status.add_row("Context", f"[green]✓ {Path(self.context_path).name}[/green]")
        else:
            status.add_row("Context", "[red]✗ Not selected[/red]")
        
        # Mode
        mode = "[yellow]Lightweight (no API calls)[/yellow]" if self.lightweight_mode else "[cyan]Full LLM Evaluation[/cyan]"
        status.add_row("Mode", mode)
        
        self.console.print(Panel(status, title="[bold]Current Configuration[/bold]", border_style="dim"))
    
    def _configure_api_key(self):
        """Configure API key interactively."""
        self.console.clear()
        self.console.print(Panel(
            "[bold]🔑 API Key Configuration[/bold]\n\n"
            "Choose your LLM provider and enter your API key.\n"
            "The key will be used for this session only.",
            border_style="blue"
        ))
        
        # Provider selection
        self.console.print("\n[bold]Select Provider:[/bold]")
        self.console.print("  1. OpenAI (GPT-4o-mini) - Recommended")
        self.console.print("  2. Google (Gemini 1.5 Flash)")
        self.console.print("  3. Skip (use lightweight mode)")
        
        provider_choice = Prompt.ask("\n[cyan]Provider[/cyan]", choices=["1", "2", "3"], default="1")
        
        if provider_choice == "3":
            self.lightweight_mode = True
            self.api_key = None
            self.console.print("\n[yellow]✓ Using lightweight mode (no API calls)[/yellow]")
        else:
            self.provider = "openai" if provider_choice == "1" else "google"
            self.lightweight_mode = False
            
            # Get API key
            self.console.print(f"\n[dim]Get your API key from:[/dim]")
            if self.provider == "openai":
                self.console.print("[dim]  https://platform.openai.com/api-keys[/dim]")
            else:
                self.console.print("[dim]  https://aistudio.google.com/app/apikey[/dim]")
            
            self.api_key = Prompt.ask("\n[cyan]Enter API Key[/cyan]", password=True)
            
            if self.api_key:
                # Set environment variable for this session
                env_var = "OPENAI_API_KEY" if self.provider == "openai" else "GOOGLE_API_KEY"
                os.environ[env_var] = self.api_key
                self.console.print(f"\n[green]✓ API key saved for this session ({self.provider.upper()})[/green]")
            else:
                self.lightweight_mode = True
                self.console.print("\n[yellow]No key entered. Using lightweight mode.[/yellow]")
        
        Prompt.ask("\n[dim]Press Enter to continue[/dim]")
        self.console.clear()
        self._show_welcome()
    
    def _select_files(self):
        """Select conversation and context JSON files."""
        self.console.clear()
        self.console.print(Panel(
            "[bold]📁 File Selection[/bold]\n\n"
            "Select your conversation and context JSON files.\n"
            "You can enter the full path or a relative path.",
            border_style="blue"
        ))
        
        # Show available sample files
        self._show_sample_files()
        
        # Conversation file
        self.console.print("\n[bold]Conversation JSON:[/bold]")
        conv_path = Prompt.ask(
            "[cyan]Enter path[/cyan]",
            default=self.conversation_path or "tests/fixtures/test_conversation.json"
        )
        
        if Path(conv_path).exists():
            self.conversation_path = conv_path
            self.console.print(f"[green]✓ Found: {conv_path}[/green]")
        else:
            self.console.print(f"[red]✗ File not found: {conv_path}[/red]")
        
        # Context file
        self.console.print("\n[bold]Context Vectors JSON:[/bold]")
        ctx_path = Prompt.ask(
            "[cyan]Enter path[/cyan]",
            default=self.context_path or "tests/fixtures/test_context.json"
        )
        
        if Path(ctx_path).exists():
            self.context_path = ctx_path
            self.console.print(f"[green]✓ Found: {ctx_path}[/green]")
        else:
            self.console.print(f"[red]✗ File not found: {ctx_path}[/red]")
        
        Prompt.ask("\n[dim]Press Enter to continue[/dim]")
        self.console.clear()
        self._show_welcome()
    
    def _show_sample_files(self):
        """Show available sample files in the project."""
        self.console.print("\n[bold dim]Available sample files:[/bold dim]")
        
        sample_dirs = ["tests/fixtures", "Samplejsons"]
        found_files = []
        
        for sample_dir in sample_dirs:
            if Path(sample_dir).exists():
                for f in Path(sample_dir).glob("*.json"):
                    found_files.append(str(f))
        
        if found_files:
            for f in found_files[:6]:  # Show max 6 files
                self.console.print(f"  [dim]• {f}[/dim]")
        else:
            self.console.print("  [dim]No sample files found[/dim]")
    
    def _run_evaluation(self):
        """Run the evaluation pipeline."""
        self.console.clear()
        
        # Validate files are selected
        if not self.conversation_path or not Path(self.conversation_path).exists():
            self.console.print("[red]Error: Please select a valid conversation file first (Option 2)[/red]")
            Prompt.ask("\n[dim]Press Enter to continue[/dim]")
            self.console.clear()
            self._show_welcome()
            return
        
        if not self.context_path or not Path(self.context_path).exists():
            self.console.print("[red]Error: Please select a valid context file first (Option 2)[/red]")
            Prompt.ask("\n[dim]Press Enter to continue[/dim]")
            self.console.clear()
            self._show_welcome()
            return
        
        # Check if we should use lightweight mode
        has_api_key = self.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        use_lightweight = self.lightweight_mode or not has_api_key
        
        self.console.print(Panel(
            f"[bold]▶️  Running Evaluation[/bold]\n\n"
            f"Conversation: {self.conversation_path}\n"
            f"Context: {self.context_path}\n"
            f"Mode: {'Lightweight' if use_lightweight else 'Full LLM'}",
            border_style="green"
        ))
        
        try:
            from evaluator import EvaluationPipeline
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=self.console
            ) as progress:
                task = progress.add_task("[cyan]Initializing pipeline...", total=None)
                
                pipeline = EvaluationPipeline(
                    llm_provider=self.provider if not use_lightweight else None,
                    lightweight_mode=use_lightweight
                )
                
                progress.update(task, description="[cyan]Evaluating responses...")
                
                result = pipeline.evaluate_sync(
                    conversation_path=self.conversation_path,
                    context_path=self.context_path
                )
            
            # Display results
            self._show_results(result)
            
            # Ask to save results
            if Confirm.ask("\n[cyan]Save results to file?[/cyan]", default=False):
                output_path = Prompt.ask("[cyan]Output path[/cyan]", default="results/evaluation.json")
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_path).write_text(result.model_dump_json(indent=2))
                self.console.print(f"\n[green]✓ Results saved to {output_path}[/green]")
        
        except Exception as e:
            self.console.print(f"\n[red]Error during evaluation: {e}[/red]")
        
        Prompt.ask("\n[dim]Press Enter to continue[/dim]")
        self.console.clear()
        self._show_welcome()
    
    def _show_results(self, result):
        """Display evaluation results in a beautiful format."""
        self.console.print()
        
        # Overall Scores
        scores_table = Table(title="📊 Overall Scores", box=box.ROUNDED, border_style="green")
        scores_table.add_column("Metric", style="bold")
        scores_table.add_column("Score", justify="center")
        scores_table.add_column("Visual", justify="left", width=20)
        
        def score_bar(score):
            filled = int(score * 10)
            return "█" * filled + "░" * (10 - filled)
        
        def score_color(score):
            if score >= 0.8:
                return "green"
            elif score >= 0.5:
                return "yellow"
            return "red"
        
        scores = [
            ("Relevance", result.overall_scores.average_relevance),
            ("Completeness", result.overall_scores.average_completeness),
            ("Factual Accuracy", result.overall_scores.average_factual_accuracy),
        ]
        
        for name, score in scores:
            color = score_color(score)
            scores_table.add_row(
                name,
                f"[{color}]{score:.1%}[/{color}]",
                f"[{color}]{score_bar(score)}[/{color}]"
            )
        
        # Hallucination rate (lower is better)
        hr = result.overall_scores.hallucination_rate
        hr_color = "green" if hr < 0.1 else ("yellow" if hr < 0.3 else "red")
        scores_table.add_row(
            "Hallucination Rate",
            f"[{hr_color}]{hr:.1%}[/{hr_color}]",
            f"[{hr_color}]{score_bar(1-hr)}[/{hr_color}]"
        )
        
        self.console.print(scores_table)
        
        # Performance Metrics
        metrics_table = Table(title="⚡ Performance Metrics", box=box.ROUNDED, border_style="blue")
        metrics_table.add_column("Metric", style="bold")
        metrics_table.add_column("Value", justify="right")
        
        metrics_table.add_row("Chat ID", str(result.chat_id))
        metrics_table.add_row("AI Turns Evaluated", str(result.metrics.ai_turns_evaluated))
        metrics_table.add_row("Total Latency", f"{result.metrics.total_latency_ms:.0f} ms")
        metrics_table.add_row("Tokens Used", f"{result.metrics.total_tokens:,}")
        metrics_table.add_row("Estimated Cost", f"${result.metrics.estimated_cost_usd:.6f}")
        
        self.console.print(metrics_table)
        
        # Hallucinations found
        if result.overall_scores.total_hallucinations > 0:
            self.console.print()
            self.console.print(Panel(
                f"[bold red]⚠️  {result.overall_scores.total_hallucinations} Hallucination(s) Detected![/bold red]",
                border_style="red"
            ))
            
            for turn_eval in result.turn_evaluations:
                for h in turn_eval.hallucinations:
                    self.console.print(f"  [red]Turn {turn_eval.turn}:[/red] {h.claim[:80]}...")
                    self.console.print(f"    [dim]→ {h.explanation}[/dim]")
    
    def _show_help(self):
        """Show help information."""
        self.console.clear()
        
        help_text = """
# 📖 Help & Documentation

## What is this tool?

This LLM Evaluation Pipeline tests AI chatbot responses for:

1. **Relevance & Completeness** - Does the AI answer the question fully?
2. **Hallucination Detection** - Does the AI make up facts?
3. **Latency & Cost Tracking** - How fast and expensive is evaluation?

## How to use

1. **Configure API Key** (Optional)
   - Get an OpenAI or Google API key
   - Without a key, the tool runs in "lightweight mode"

2. **Select JSON Files**
   - Choose your conversation JSON (chat history)
   - Choose your context JSON (vector database output)

3. **Run Evaluation**
   - View scores and metrics
   - Optionally save results to a file

## Modes

- **Full LLM Mode**: Uses GPT-4o-mini or Gemini for accurate evaluation
- **Lightweight Mode**: Fast keyword-based analysis (no API costs)

## Command Line Usage

```bash
python main.py -c conversation.json -x context.json --verbose
python main.py --help  # See all options
```
        """
        
        self.console.print(Markdown(help_text))
        
        Prompt.ask("\n[dim]Press Enter to continue[/dim]")
        self.console.clear()
        self._show_welcome()
    
    def _show_goodbye(self):
        """Show goodbye message."""
        self.console.print()
        self.console.print(Panel(
            "[bold cyan]Thank you for using the LLM Evaluation Pipeline![/bold cyan]\n\n"
            "[dim]For more information, see the README.md file.[/dim]",
            border_style="cyan"
        ))


def launch_interactive_ui():
    """Launch the interactive UI."""
    ui = InteractiveUI()
    ui.run()


if __name__ == "__main__":
    launch_interactive_ui()
