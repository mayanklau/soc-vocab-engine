"""
SOC Vocabulary Engine - Command Line Interface
Enterprise CLI for corpus management, tokenizer training, evaluation, and export.
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich import box

from src.core.config import get_settings
from src.corpus.cybersecurity_corpus import CybersecurityCorpus
from src.corpus.augmentation import CorpusAugmenter
from src.tokenizers.trainer import TokenizerTrainer, MultiTokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer
from src.agents.profile_manager import AgentVocabManager
from src.evaluation.evaluator import VocabEvaluator

console = Console()


def _banner():
    console.print(Panel.fit(
        "[bold cyan]SOC Vocabulary Engine v1.0.0[/bold cyan]\n"
        "[dim]Enterprise Cybersecurity Vocabulary Training Platform[/dim]",
        border_style="cyan",
    ))


@click.group()
@click.version_option(version="1.0.0", prog_name="soc-vocab-engine")
def cli():
    """SOC Vocabulary Engine - Train cybersecurity vocabularies for SOC agents and chatbots."""
    pass


# ─── Corpus Commands ─────────────────────────────────────────────────────────

@cli.group()
def corpus():
    """Manage the cybersecurity corpus."""
    pass


@corpus.command("stats")
def corpus_stats():
    """Display corpus statistics."""
    _banner()
    c = CybersecurityCorpus()
    stats = c.get_statistics()

    table = Table(title="Corpus Statistics", box=box.ROUNDED, border_style="cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Total Entries", str(stats["total_entries"]))
    table.add_row("Total Aliases", str(stats["total_aliases"]))
    table.add_row("Total Context Sentences", str(stats["total_context_sentences"]))
    table.add_row("Domains", str(len(stats["domains"])))
    console.print(table)

    domain_table = Table(title="Entries by Domain", box=box.SIMPLE, border_style="blue")
    domain_table.add_column("Domain", style="bold")
    domain_table.add_column("Entries", justify="right", style="yellow")

    for domain, count in sorted(stats["domains"].items(), key=lambda x: x[1], reverse=True):
        domain_table.add_row(domain, str(count))
    console.print(domain_table)


@corpus.command("export")
@click.option("--format", "fmt", type=click.Choice(["json", "txt", "csv"]), default="json")
@click.option("--domain", default=None, help="Filter by domain")
@click.option("--agent", default=None, help="Filter by agent")
@click.option("--output", "-o", default=None, help="Output file path")
def corpus_export(fmt, domain, agent, output):
    """Export corpus data."""
    _banner()
    c = CybersecurityCorpus()

    if fmt == "json":
        data = c.export_vocabulary_json()
        if domain:
            data = [e for e in data if e["domain"] == domain]
        if agent:
            data = [e for e in data if agent in e.get("agent_relevance", [])]
        content = json.dumps(data, indent=2)
    elif fmt == "txt":
        lines = c.get_training_corpus()
        content = "\n".join(lines)
    else:
        lines = ["term,domain,definition,abbreviation,aliases,agents"]
        for e in c.entries:
            if domain and e.domain != domain:
                continue
            if agent and agent not in e.agent_relevance:
                continue
            lines.append(f'"{e.term}","{e.domain}","{e.definition}","{e.abbreviation or ""}","{"|".join(e.aliases)}","{"|".join(e.agent_relevance)}"')
        content = "\n".join(lines)

    if output:
        Path(output).write_text(content)
        console.print(f"[green]✓ Exported to {output}[/green]")
    else:
        console.print(content)


@corpus.command("search")
@click.argument("query")
@click.option("--limit", default=10, help="Max results")
def corpus_search(query, limit):
    """Search the vocabulary corpus."""
    c = CybersecurityCorpus()
    query_lower = query.lower()
    results = []

    for entry in c.entries:
        score = 0
        if query_lower in entry.term.lower():
            score += 10
        if entry.abbreviation and query_lower == entry.abbreviation.lower():
            score += 15
        if any(query_lower in a.lower() for a in entry.aliases):
            score += 8
        if query_lower in entry.definition.lower():
            score += 5

        if score > 0:
            results.append((entry, score))

    results.sort(key=lambda x: x[1], reverse=True)

    table = Table(title=f"Search Results: '{query}'", box=box.ROUNDED)
    table.add_column("Term", style="bold cyan")
    table.add_column("Domain", style="yellow")
    table.add_column("Definition", max_width=60)
    table.add_column("Score", justify="right", style="green")

    for entry, score in results[:limit]:
        table.add_row(entry.term, entry.domain, entry.definition[:60], str(score))

    console.print(table)
    console.print(f"[dim]Found {len(results)} results[/dim]")


# ─── Tokenizer Commands ─────────────────────────────────────────────────────

@cli.group()
def tokenizer():
    """Train and manage tokenizers."""
    pass


@tokenizer.command("train")
@click.option("--type", "tok_type", type=click.Choice(["bpe", "wordpiece", "unigram"]), default="bpe")
@click.option("--vocab-size", default=52000, help="Vocabulary size")
@click.option("--agent", default=None, help="Train for specific agent")
@click.option("--augment/--no-augment", default=True, help="Apply corpus augmentation")
@click.option("--output", "-o", default=None, help="Output directory")
def tokenizer_train(tok_type, vocab_size, agent, augment, output):
    """Train a tokenizer."""
    _banner()

    c = CybersecurityCorpus()
    aug = CorpusAugmenter()

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  BarColumn(), console=console) as progress:

        task = progress.add_task("Preparing corpus...", total=3)

        if agent:
            mgr = AgentVocabManager(c, aug)
            corpus_lines = mgr.generate_agent_corpus(agent)
            progress.update(task, advance=1, description=f"Training {tok_type} for {agent}...")
        else:
            corpus_lines = c.get_training_corpus()
            if augment:
                corpus_lines = aug.augment_corpus(corpus_lines)
            progress.update(task, advance=1, description=f"Training {tok_type} tokenizer...")

        start = time.time()
        trainer = TokenizerTrainer(tokenizer_type=tok_type, vocab_size=vocab_size)
        trainer.train_from_corpus(corpus_lines)
        elapsed = time.time() - start
        progress.update(task, advance=1, description="Saving...")

        if output:
            out_path = Path(output)
            out_path.mkdir(parents=True, exist_ok=True)
            trainer.save(str(out_path))
            progress.update(task, advance=1, description="Done!")
            console.print(f"[green]✓ Saved to {output}[/green]")
        else:
            progress.update(task, advance=1)

    console.print(Panel(
        f"[bold green]Training Complete[/bold green]\n"
        f"Type: {tok_type} | Vocab: {len(trainer.get_vocab()):,} | "
        f"Time: {elapsed:.2f}s | Agent: {agent or 'general'}",
        border_style="green",
    ))


@tokenizer.command("compare")
@click.option("--output", "-o", default=None, help="Output JSON path")
def tokenizer_compare(output):
    """Compare all tokenizer algorithms."""
    _banner()

    c = CybersecurityCorpus()
    corpus_lines = c.get_training_corpus()

    with console.status("[bold cyan]Training and comparing tokenizers..."):
        multi = MultiTokenizerTrainer()
        result = multi.compare_tokenizers(corpus_lines)

    table = Table(title="Tokenizer Comparison", box=box.ROUNDED, border_style="cyan")
    table.add_column("Tokenizer", style="bold")
    table.add_column("Vocab Size", justify="right")
    table.add_column("Avg Tokens/Sent", justify="right")
    table.add_column("Coverage", justify="right", style="green")

    for r in result["results"]:
        table.add_row(
            r["tokenizer"],
            f"{r['vocab_size']:,}",
            f"{r['avg_tokens_per_sentence']:.1f}",
            f"{r.get('coverage', 'N/A')}",
        )
    console.print(table)

    console.print(f"\n[bold]Best Coverage:[/bold] {result['best_coverage']}")
    console.print(f"[bold]Best Compression:[/bold] {result['best_compression']}")
    console.print(f"[bold]Best Overall:[/bold] {result['best_overall']}")

    if output:
        Path(output).write_text(json.dumps(result, indent=2))
        console.print(f"[green]✓ Report saved to {output}[/green]")


@tokenizer.command("encode")
@click.argument("text")
@click.option("--type", "tok_type", type=click.Choice(["bpe", "wordpiece", "unigram"]), default="bpe")
def tokenizer_encode(text, tok_type):
    """Encode text with a trained tokenizer (trains on-the-fly if needed)."""
    c = CybersecurityCorpus()
    corpus_lines = c.get_training_corpus()

    with console.status("Training tokenizer..."):
        trainer = TokenizerTrainer(tokenizer_type=tok_type)
        trainer.train_from_corpus(corpus_lines)

    result = trainer.encode(text)
    console.print(f"[bold]Input:[/bold] {text}")
    console.print(f"[bold]Tokens:[/bold] {result['tokens']}")
    console.print(f"[bold]IDs:[/bold] {result['ids']}")
    console.print(f"[bold]Count:[/bold] {len(result['tokens'])}")


# ─── Security Tokenizer Commands ─────────────────────────────────────────────

@cli.group()
def security():
    """Security-aware tokenization and IOC extraction."""
    pass


@security.command("tokenize")
@click.argument("text")
def security_tokenize(text):
    """Security-aware tokenization."""
    st = SecurityPreTokenizer()
    tokens = st.tokenize(text)

    table = Table(title="Security Tokens", box=box.SIMPLE)
    table.add_column("Token", style="cyan")
    table.add_column("Type", style="yellow")
    table.add_column("Original", style="dim")

    for t in tokens:
        table.add_row(t.text, t.token_type, t.original)
    console.print(table)


@security.command("extract-iocs")
@click.argument("text")
def security_extract_iocs(text):
    """Extract IOCs from text."""
    st = SecurityPreTokenizer()
    iocs = st.extract_iocs(text)

    table = Table(title="Extracted IOCs", box=box.ROUNDED, border_style="red")
    table.add_column("Type", style="bold red")
    table.add_column("Values", style="yellow")

    for ioc_type, values in iocs.items():
        if values:
            table.add_row(ioc_type, ", ".join(values))
    console.print(table)


# ─── Agent Commands ──────────────────────────────────────────────────────────

@cli.group()
def agent():
    """Manage SOC agent vocabulary profiles."""
    pass


@agent.command("list")
def agent_list():
    """List all agent profiles."""
    _banner()
    c = CybersecurityCorpus()
    aug = CorpusAugmenter()
    mgr = AgentVocabManager(c, aug)

    table = Table(title="SOC Agent Profiles", box=box.ROUNDED, border_style="cyan")
    table.add_column("Agent", style="bold cyan")
    table.add_column("Display Name", style="white")
    table.add_column("Vocab Size", justify="right", style="green")
    table.add_column("Tokenizer", style="yellow")
    table.add_column("Primary Domains", max_width=40)

    for name in mgr.list_agents():
        p = mgr.get_profile(name)
        table.add_row(
            name, p.display_name, f"{p.vocab_size:,}",
            p.tokenizer_type, ", ".join(p.primary_domains[:3]),
        )
    console.print(table)


@agent.command("info")
@click.argument("agent_name")
def agent_info(agent_name):
    """Show detailed agent profile."""
    c = CybersecurityCorpus()
    aug = CorpusAugmenter()
    mgr = AgentVocabManager(c, aug)

    try:
        p = mgr.get_profile(agent_name)
    except KeyError:
        console.print(f"[red]Agent '{agent_name}' not found[/red]")
        return

    console.print(Panel(
        f"[bold]{p.display_name}[/bold]\n"
        f"Vocab Size: {p.vocab_size:,}\n"
        f"Tokenizer: {p.tokenizer_type}\n"
        f"Primary Domains: {', '.join(p.primary_domains)}\n"
        f"Secondary Domains: {', '.join(p.secondary_domains)}\n"
        f"Domain Weights: {json.dumps(p.domain_weights, indent=2)}",
        title=f"Agent: {agent_name}",
        border_style="cyan",
    ))


@agent.command("train")
@click.argument("agent_name")
@click.option("--output", "-o", default=None)
def agent_train(agent_name, output):
    """Train tokenizer for a specific agent."""
    c = CybersecurityCorpus()
    aug = CorpusAugmenter()
    mgr = AgentVocabManager(c, aug)

    with console.status(f"[bold cyan]Training tokenizer for {agent_name}..."):
        start = time.time()
        trainer = mgr.train_agent_tokenizer(agent_name)
        elapsed = time.time() - start

    console.print(f"[green]✓ Trained in {elapsed:.2f}s | Vocab: {len(trainer.get_vocab()):,}[/green]")

    if output:
        Path(output).mkdir(parents=True, exist_ok=True)
        trainer.save(output)
        console.print(f"[green]✓ Saved to {output}[/green]")


@agent.command("train-all")
@click.option("--output-dir", "-o", default="data/models")
def agent_train_all(output_dir):
    """Train tokenizers for all agents."""
    _banner()
    c = CybersecurityCorpus()
    aug = CorpusAugmenter()
    mgr = AgentVocabManager(c, aug)

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  BarColumn(), console=console) as progress:
        agents = mgr.list_agents()
        task = progress.add_task("Training agents...", total=len(agents))

        for name in agents:
            progress.update(task, description=f"Training {name}...")
            trainer = mgr.train_agent_tokenizer(name)
            out = Path(output_dir) / name
            out.mkdir(parents=True, exist_ok=True)
            trainer.save(str(out))
            progress.advance(task)

    console.print(f"[bold green]✓ All {len(agents)} agents trained and saved to {output_dir}[/bold green]")


# ─── Evaluation Commands ─────────────────────────────────────────────────────

@cli.group()
def evaluate():
    """Evaluate tokenizer quality."""
    pass


@evaluate.command("run")
@click.option("--type", "tok_type", type=click.Choice(["bpe", "wordpiece", "unigram"]), default="bpe")
@click.option("--output", "-o", default=None)
def evaluate_run(tok_type, output):
    """Run evaluation on a tokenizer."""
    _banner()
    c = CybersecurityCorpus()
    corpus_lines = c.get_training_corpus()
    evaluator = VocabEvaluator(c)

    with console.status("Training and evaluating..."):
        trainer = TokenizerTrainer(tokenizer_type=tok_type)
        trainer.train_from_corpus(corpus_lines)
        result = evaluator.evaluate_tokenizer(trainer, name=tok_type)
        report = evaluator.generate_eval_report(trainer, name=tok_type)

    table = Table(title=f"Evaluation: {tok_type}", box=box.ROUNDED, border_style="cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Vocab Size", f"{result.vocab_size:,}")
    table.add_row("OOV Rate", f"{result.oov_rate:.4f}")
    table.add_row("Coverage Rate", f"{result.coverage_rate:.4f}")
    table.add_row("Avg Tokens/Sentence", f"{result.avg_tokens_per_sentence:.2f}")
    table.add_row("Compression Ratio", f"{result.compression_ratio:.4f}")
    console.print(table)

    quality = report.get("quality_assessment", {})
    rating = quality.get("rating", "UNKNOWN")
    color = "green" if rating == "EXCELLENT" else "yellow" if rating == "GOOD" else "red"
    console.print(f"\n[bold {color}]Quality: {rating}[/bold {color}]")

    if output:
        Path(output).write_text(json.dumps(report, indent=2, default=str))
        console.print(f"[green]✓ Report saved to {output}[/green]")


# ─── Server Command ──────────────────────────────────────────────────────────

@cli.command()
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8600, type=int)
@click.option("--workers", default=4, type=int)
@click.option("--reload/--no-reload", default=False)
def serve(host, port, workers, reload):
    """Start the API server."""
    _banner()
    console.print(f"[bold cyan]Starting API server at {host}:{port}[/bold cyan]")

    import uvicorn
    uvicorn.run(
        "src.api.service:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
        log_level="info",
    )


# ─── Quick Start ─────────────────────────────────────────────────────────────

@cli.command("quickstart")
@click.option("--output-dir", "-o", default="data")
def quickstart(output_dir):
    """Run full pipeline: corpus → train all → evaluate → export."""
    _banner()
    console.print("[bold cyan]Running full pipeline...[/bold cyan]\n")

    c = CybersecurityCorpus()
    aug = CorpusAugmenter()
    mgr = AgentVocabManager(c, aug)
    evaluator = VocabEvaluator(c)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: Export corpus
    console.print("[bold]1/4 Exporting corpus...[/bold]")
    corpus_data = c.export_vocabulary_json()
    (out / "corpus.json").write_text(json.dumps(corpus_data, indent=2))
    console.print(f"  [green]✓ {len(corpus_data)} entries exported[/green]")

    # Step 2: Train all agents
    console.print("[bold]2/4 Training all agents...[/bold]")
    for name in mgr.list_agents():
        start = time.time()
        trainer = mgr.train_agent_tokenizer(name)
        model_dir = out / "models" / name
        model_dir.mkdir(parents=True, exist_ok=True)
        trainer.save(str(model_dir))
        console.print(f"  [green]✓ {name}: {len(trainer.get_vocab()):,} vocab, {time.time()-start:.1f}s[/green]")

    # Step 3: Compare tokenizers
    console.print("[bold]3/4 Comparing tokenizer algorithms...[/bold]")
    multi = MultiTokenizerTrainer()
    corpus_lines = c.get_training_corpus()
    comparison = multi.compare_tokenizers(corpus_lines)
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2, default=str))
    console.print(f"  [green]✓ Best overall: {comparison['best_overall']}[/green]")

    # Step 4: Generate evaluation reports
    console.print("[bold]4/4 Running evaluations...[/bold]")
    for tok_name, trainer in multi.trainers.items():
        report = evaluator.generate_eval_report(trainer, name=tok_name)
        (out / f"eval_{tok_name}.json").write_text(json.dumps(report, indent=2, default=str))
    console.print("  [green]✓ Evaluation reports generated[/green]")

    console.print(Panel(
        f"[bold green]Pipeline Complete![/bold green]\n"
        f"Output: {out.absolute()}\n"
        f"Agents: {len(mgr.list_agents())} | Corpus: {len(corpus_data)} entries",
        border_style="green",
    ))


if __name__ == "__main__":
    cli()
