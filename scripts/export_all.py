#!/usr/bin/env python3
"""
SOC Vocabulary Engine - Export All Artifacts
Exports corpus files, agent vocabularies, chatbot config, and evaluation reports.

Usage:
    python scripts/export_all.py [--output-dir ./exports]
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.corpus.cybersecurity_corpus import CybersecurityCorpus
from src.corpus.augmentation import CorpusAugmenter
from src.tokenizers.trainer import TokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer
from src.agents.profile_manager import AgentVocabManager
from src.chatbot.vocab_manager import ChatbotVocabManager
from src.evaluation.evaluator import VocabEvaluator
from src.utils.file_utils import ensure_directory, safe_write_json, safe_write_text
from src.utils.logging import setup_logging

console = Console()


def export_all(output_dir: str = "./exports"):
    setup_logging(level="INFO")
    base = Path(output_dir)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    export_dir = base / f"soc_vocab_export_{timestamp}"

    console.print(f"[bold cyan]Exporting to: {export_dir}[/bold cyan]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        # ── Corpus Export ────────────────────────────────────
        task = progress.add_task("Exporting corpus...", total=4)
        corpus = CybersecurityCorpus()
        augmenter = CorpusAugmenter()

        corpus_dir = ensure_directory(export_dir / "corpus")
        corpus.generate_training_file(str(corpus_dir / "full_training_corpus.txt"))
        progress.advance(task)

        corpus.export_vocabulary_json(str(corpus_dir / "vocabulary.json"))
        progress.advance(task)

        safe_write_json(corpus.get_statistics(), corpus_dir / "corpus_statistics.json")
        progress.advance(task)

        safe_write_json(corpus.get_abbreviation_map(), corpus_dir / "abbreviation_map.json")
        progress.advance(task)

        # ── Agent Vocabularies ───────────────────────────────
        agent_manager = AgentVocabManager()
        agents = agent_manager.list_agents()
        task2 = progress.add_task("Exporting agent vocabularies...", total=len(agents))
        agent_dir = ensure_directory(export_dir / "agents")

        for agent_name in agents:
            agent_sub = ensure_directory(agent_dir / agent_name)
            agent_manager.export_agent_corpus(
                agent_name, str(agent_sub / f"{agent_name}_corpus.txt")
            )
            profile = agent_manager.get_profile(agent_name)
            safe_write_json({
                "name": profile.name,
                "description": profile.description,
                "primary_domains": profile.primary_domains,
                "secondary_domains": profile.secondary_domains,
                "domain_weights": profile.domain_weights,
                "vocab_size": profile.vocab_size,
                "tokenizer_type": profile.tokenizer_type,
            }, agent_sub / f"{agent_name}_profile.json")
            progress.advance(task2)

        safe_write_json(
            agent_manager.get_agent_statistics(),
            agent_dir / "all_agents_statistics.json",
        )

        # ── Chatbot Config ───────────────────────────────────
        task3 = progress.add_task("Exporting chatbot config...", total=3)
        chatbot = ChatbotVocabManager()
        chatbot_dir = ensure_directory(export_dir / "chatbot")

        chatbot.export_chatbot_config(chatbot_dir / "chatbot_config.json")
        progress.advance(task3)

        training_data = chatbot.get_intent_training_data()
        safe_write_json(training_data, chatbot_dir / "intent_training_data.json")
        progress.advance(task3)

        chatbot_corpus = chatbot.get_training_corpus()
        safe_write_text(chatbot_corpus, chatbot_dir / "chatbot_training_corpus.txt")
        progress.advance(task3)

        # ── Tokenizer Training & Evaluation ──────────────────
        task4 = progress.add_task("Training & evaluating tokenizers...", total=3)
        tok_dir = ensure_directory(export_dir / "tokenizers")
        evaluator = VocabEvaluator()
        training_corpus = corpus.get_training_corpus()
        test_sentences = training_corpus[:300]

        for algo in ["bpe", "wordpiece", "unigram"]:
            trainer = TokenizerTrainer(algorithm=algo, vocab_size=5000)
            trainer.train_from_corpus(training_corpus)
            trainer.save(str(tok_dir / f"{algo}_tokenizer.json"))

            result = evaluator.evaluate_tokenizer(
                tokenizer=trainer,
                test_sentences=test_sentences,
                tokenizer_name=f"{algo}_5k",
            )
            safe_write_json({
                "tokenizer_name": result.tokenizer_name,
                "vocab_size": result.vocab_size,
                "oov_rate": result.oov_rate,
                "coverage_rate": result.coverage_rate,
                "avg_token_length": result.avg_token_length,
                "compression_ratio": result.compression_ratio,
                "total_tokens_encoded": result.total_tokens_encoded,
            }, tok_dir / f"{algo}_evaluation.json")
            progress.advance(task4)

    # ── Export Manifest ──────────────────────────────────────
    all_files = list(export_dir.rglob("*"))
    file_count = sum(1 for f in all_files if f.is_file())
    total_size = sum(f.stat().st_size for f in all_files if f.is_file())

    manifest = {
        "project": "SOC Vocabulary Engine",
        "version": "1.0.0",
        "export_timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "total_files": file_count,
        "total_size_bytes": total_size,
        "sections": {
            "corpus": str(export_dir / "corpus"),
            "agents": str(export_dir / "agents"),
            "chatbot": str(export_dir / "chatbot"),
            "tokenizers": str(export_dir / "tokenizers"),
        },
    }
    safe_write_json(manifest, export_dir / "manifest.json")

    console.print(f"\n[bold green]✓ Export complete![/bold green]")
    console.print(f"  Directory: {export_dir}")
    console.print(f"  Files: {file_count}")
    console.print(f"  Size: {total_size / 1024:.1f} KB")


def parse_args():
    parser = argparse.ArgumentParser(description="Export SOC Vocabulary Engine artifacts")
    parser.add_argument("--output-dir", default="./exports", help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_all(args.output_dir)
