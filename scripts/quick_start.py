#!/usr/bin/env python3
"""
SOC Vocabulary Engine - Quick Start Example
Trains tokenizers for all SOC agents and evaluates them.

Usage:
    python scripts/quick_start.py
"""

import sys
import json
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from src.corpus.cybersecurity_corpus import CybersecurityCorpus
from src.corpus.augmentation import CorpusAugmenter
from src.tokenizers.trainer import TokenizerTrainer, MultiTokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer
from src.agents.profile_manager import AgentVocabManager
from src.chatbot.vocab_manager import ChatbotVocabManager
from src.evaluation.evaluator import VocabEvaluator
from src.utils.logging import setup_logging

console = Console()


def main():
    setup_logging(level="INFO")

    console.print(Panel.fit(
        "[bold cyan]SOC Vocabulary Engine v1.0.0[/bold cyan]\n"
        "Enterprise Cybersecurity Vocabulary Training Platform",
        border_style="cyan",
    ))

    # ── Step 1: Generate Corpus ──────────────────────────────
    console.print("\n[bold yellow]Step 1:[/bold yellow] Generating cybersecurity corpus...")
    corpus = CybersecurityCorpus()
    stats = corpus.get_statistics()

    stats_table = Table(title="Corpus Statistics")
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="green", justify="right")
    stats_table.add_row("Total Entries", str(stats["total_entries"]))
    stats_table.add_row("Domains", str(len(stats["domains"])))
    stats_table.add_row("Agent Mappings", str(len(stats.get("agents", {}))))
    console.print(stats_table)

    # Show domain breakdown
    domain_table = Table(title="Domain Coverage")
    domain_table.add_column("Domain", style="cyan")
    domain_table.add_column("Entries", style="green", justify="right")
    for domain, count in sorted(stats["domains"].items(), key=lambda x: -x[1])[:15]:
        domain_table.add_row(domain, str(count))
    console.print(domain_table)

    # ── Step 2: Compare Tokenizer Algorithms ─────────────────
    console.print("\n[bold yellow]Step 2:[/bold yellow] Comparing tokenizer algorithms...")
    training_corpus = corpus.get_training_corpus()
    console.print(f"  Training corpus: {len(training_corpus)} sentences")

    multi_trainer = MultiTokenizerTrainer(vocab_size=5000)
    multi_trainer.train_all(training_corpus)

    test_sentence = (
        "The SOC analyst detected a brute force attack from IP 192.168.1.100 "
        "targeting the domain controller using MITRE ATT&CK technique T1110."
    )
    comparison = multi_trainer.compare_encodings(test_sentence)

    comp_table = Table(title="Tokenizer Algorithm Comparison")
    comp_table.add_column("Algorithm", style="cyan")
    comp_table.add_column("Tokens", style="green", justify="right")
    for result in comparison:
        comp_table.add_row(result["algorithm"], str(result["token_count"]))
    console.print(comp_table)

    # ── Step 3: Security Pre-tokenization ────────────────────
    console.print("\n[bold yellow]Step 3:[/bold yellow] Security-aware pre-tokenization...")
    sec_tokenizer = SecurityPreTokenizer()

    sample_text = (
        "Alert: Connection from 203.0.113.42 to internal host via CVE-2021-44228. "
        "Hash: d41d8cd98f00b204e9800998ecf8427e. MITRE: T1059.001."
    )
    tokens = sec_tokenizer.tokenize(sample_text)
    console.print(f"  Input: {sample_text}")
    console.print(f"  Extracted {len(tokens)} security tokens:")
    for token in tokens[:10]:
        console.print(f"    [{token.token_type}] {token.text}")

    # ── Step 4: Train Agent Tokenizers ───────────────────────
    console.print("\n[bold yellow]Step 4:[/bold yellow] Training agent-specific tokenizers...")
    agent_manager = AgentVocabManager()

    agent_table = Table(title="Agent Tokenizer Training")
    agent_table.add_column("Agent", style="cyan")
    agent_table.add_column("Vocab Size", style="green", justify="right")
    agent_table.add_column("Corpus Size", style="yellow", justify="right")
    agent_table.add_column("Status", style="bold green")

    for agent_name in agent_manager.list_agents():
        profile = agent_manager.get_profile(agent_name)
        agent_corpus = agent_manager.generate_agent_corpus(agent_name)
        agent_table.add_row(
            agent_name,
            f"{profile.vocab_size:,}",
            str(len(agent_corpus)),
            "✓ Ready",
        )
    console.print(agent_table)

    # ── Step 5: Chatbot Vocabulary ───────────────────────────
    console.print("\n[bold yellow]Step 5:[/bold yellow] Chatbot vocabulary analysis...")
    chatbot = ChatbotVocabManager()
    chat_stats = chatbot.get_statistics()

    chat_table = Table(title="Chatbot Vocabulary Statistics")
    chat_table.add_column("Metric", style="cyan")
    chat_table.add_column("Value", style="green", justify="right")
    chat_table.add_row("Intent Categories", str(chat_stats["total_intents"]))
    chat_table.add_row("Conversation Templates", str(chat_stats["total_templates"]))
    chat_table.add_row("Pattern Variations", str(chat_stats["total_patterns"]))
    chat_table.add_row("Response Templates", str(chat_stats["total_response_templates"]))
    chat_table.add_row("Entity Types", str(chat_stats["entity_types"]))
    chat_table.add_row("Training Corpus Size", str(chat_stats["training_corpus_size"]))
    console.print(chat_table)

    # Demo intent classification
    test_queries = [
        "show me critical alerts from the last 24 hours",
        "what is the status of incident INC-5678",
        "hunt for lateral movement in the network",
        "escalate to the CISO immediately",
    ]
    console.print("\n  [bold]Intent Classification Demo:[/bold]")
    for query in test_queries:
        intents = chatbot.classify_intent(query)
        top = intents[0]
        console.print(f"    \"{query}\"")
        console.print(f"      → {top[0].value} (confidence: {top[1]:.2f})")

    # ── Step 6: Evaluation ───────────────────────────────────
    console.print("\n[bold yellow]Step 6:[/bold yellow] Running evaluation...")
    evaluator = VocabEvaluator()
    test_sentences = training_corpus[:200]

    bpe_trainer = TokenizerTrainer(algorithm="bpe", vocab_size=5000)
    bpe_trainer.train_from_corpus(training_corpus)

    eval_result = evaluator.evaluate_tokenizer(
        tokenizer=bpe_trainer,
        test_sentences=test_sentences,
        tokenizer_name="bpe_5k",
    )

    eval_table = Table(title="Evaluation Results")
    eval_table.add_column("Metric", style="cyan")
    eval_table.add_column("Value", style="green", justify="right")
    eval_table.add_row("Vocab Size", f"{eval_result.vocab_size:,}")
    eval_table.add_row("Total Tokens", f"{eval_result.total_tokens_encoded:,}")
    eval_table.add_row("OOV Rate", f"{eval_result.oov_rate:.4f}")
    eval_table.add_row("Coverage", f"{eval_result.coverage_rate:.4f}")
    eval_table.add_row("Avg Token Length", f"{eval_result.avg_token_length:.1f}")
    eval_table.add_row("Compression Ratio", f"{eval_result.compression_ratio:.2f}")
    console.print(eval_table)

    # ── Summary ──────────────────────────────────────────────
    console.print(Panel.fit(
        "[bold green]✓ SOC Vocabulary Engine Quick Start Complete![/bold green]\n\n"
        f"  Corpus: {stats['total_entries']} entries across {len(stats['domains'])} domains\n"
        f"  Agents: {len(agent_manager.list_agents())} agent profiles configured\n"
        f"  Chatbot: {chat_stats['total_intents']} intents, "
        f"{chat_stats['total_patterns']} patterns\n"
        f"  Evaluation: OOV rate {eval_result.oov_rate:.4f}, "
        f"Coverage {eval_result.coverage_rate:.4f}",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
