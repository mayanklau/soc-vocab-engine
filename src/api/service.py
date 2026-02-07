"""
SOC Vocabulary Engine - FastAPI REST API Service
Enterprise-grade API for tokenizer training, evaluation, and agent management.
"""

import asyncio
import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import structlog
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field

from src.core.config import get_settings, EngineSettings
from src.corpus.cybersecurity_corpus import CybersecurityCorpus
from src.corpus.augmentation import CorpusAugmenter
from src.tokenizers.trainer import TokenizerTrainer, MultiTokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer
from src.agents.profile_manager import AgentVocabManager
from src.evaluation.evaluator import VocabEvaluator

logger = structlog.get_logger(__name__)

# ─── Pydantic Models ────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    uptime_seconds: float
    timestamp: str

class CorpusStatsResponse(BaseModel):
    total_entries: int
    domains: dict[str, int]
    agents: dict[str, int]
    total_aliases: int
    total_context_sentences: int

class TokenizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    agent: Optional[str] = None
    tokenizer_type: str = Field(default="bpe", pattern="^(bpe|wordpiece|unigram)$")

class TokenizeResponse(BaseModel):
    tokens: list[str]
    token_ids: list[int]
    num_tokens: int
    tokenizer_type: str
    agent: Optional[str] = None

class SecurityTokenizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    extract_iocs: bool = False

class SecurityTokenizeResponse(BaseModel):
    tokens: list[dict[str, Any]]
    iocs: Optional[dict[str, list[str]]] = None
    original_length: int
    token_count: int

class TrainRequest(BaseModel):
    tokenizer_type: str = Field(default="bpe", pattern="^(bpe|wordpiece|unigram)$")
    vocab_size: int = Field(default=52000, ge=1000, le=200000)
    agent: Optional[str] = None
    augment: bool = True

class TrainResponse(BaseModel):
    status: str
    tokenizer_type: str
    vocab_size: int
    agent: Optional[str] = None
    training_time_seconds: float
    task_id: Optional[str] = None

class EvalRequest(BaseModel):
    tokenizer_type: str = Field(default="bpe", pattern="^(bpe|wordpiece|unigram)$")
    agent: Optional[str] = None

class EvalResponse(BaseModel):
    tokenizer_name: str
    vocab_size: int
    oov_rate: float
    coverage_rate: float
    avg_tokens_per_sentence: float
    compression_ratio: float
    domain_coverage: dict[str, float]
    quality_assessment: dict[str, Any]

class AgentListResponse(BaseModel):
    agents: list[dict[str, Any]]

class AgentProfileResponse(BaseModel):
    name: str
    display_name: str
    vocab_size: int
    tokenizer_type: str
    primary_domains: list[str]
    secondary_domains: list[str]
    domain_weights: dict[str, float]

class CompareResponse(BaseModel):
    results: list[dict[str, Any]]
    best_coverage: str
    best_compression: str
    best_overall: str

class ExportRequest(BaseModel):
    format: str = Field(default="json", pattern="^(json|txt|csv)$")
    domain: Optional[str] = None
    agent: Optional[str] = None

class VocabSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    domain: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=100)

class BatchTokenizeRequest(BaseModel):
    texts: list[str] = Field(..., min_items=1, max_items=100)
    tokenizer_type: str = Field(default="bpe", pattern="^(bpe|wordpiece|unigram)$")
    agent: Optional[str] = None


# ─── App State ───────────────────────────────────────────────────────────────

class AppState:
    """Singleton application state manager."""

    def __init__(self):
        self.start_time = time.time()
        self.settings: Optional[EngineSettings] = None
        self.corpus: Optional[CybersecurityCorpus] = None
        self.augmenter: Optional[CorpusAugmenter] = None
        self.security_tokenizer: Optional[SecurityPreTokenizer] = None
        self.agent_manager: Optional[AgentVocabManager] = None
        self.evaluator: Optional[VocabEvaluator] = None
        self.trained_tokenizers: dict[str, TokenizerTrainer] = {}
        self.training_tasks: dict[str, dict] = {}
        self.request_count: int = 0

    async def initialize(self):
        """Initialize all components."""
        logger.info("Initializing SOC Vocabulary Engine...")
        self.settings = get_settings()
        self.corpus = CybersecurityCorpus()
        self.augmenter = CorpusAugmenter()
        self.security_tokenizer = SecurityPreTokenizer()
        self.agent_manager = AgentVocabManager(self.corpus, self.augmenter)
        self.evaluator = VocabEvaluator(self.corpus)

        # Create data directories
        data_dir = Path(self.settings.engine.data_dir)
        for sub in ["corpora", "vocabularies", "models", "embeddings", "exports"]:
            (data_dir / sub).mkdir(parents=True, exist_ok=True)

        logger.info("SOC Vocabulary Engine initialized successfully",
                    corpus_size=len(self.corpus.entries))


state = AppState()


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await state.initialize()
    yield
    logger.info("SOC Vocabulary Engine shutting down")


# ─── App Creation ────────────────────────────────────────────────────────────

app = FastAPI(
    title="SOC Vocabulary Engine",
    description="Enterprise-grade cybersecurity vocabulary engine for training SOC agents and chatbots",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Middleware ───────────────────────────────────────────────────────────────

@app.middleware("http")
async def request_tracking(request, call_next):
    state.request_count += 1
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    response.headers["X-Request-Duration"] = f"{duration:.4f}"
    response.headers["X-Request-ID"] = f"req-{state.request_count}"
    return response


# ─── Health & Info ───────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=round(time.time() - state.start_time, 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/info", tags=["System"])
async def engine_info():
    return {
        "name": "SOC Vocabulary Engine",
        "version": "1.0.0",
        "description": "Enterprise cybersecurity vocabulary engine for SOC agent and chatbot training",
        "components": {
            "corpus_entries": len(state.corpus.entries) if state.corpus else 0,
            "trained_tokenizers": list(state.trained_tokenizers.keys()),
            "available_agents": state.agent_manager.list_agents() if state.agent_manager else [],
            "supported_tokenizers": ["bpe", "wordpiece", "unigram"],
        },
        "uptime_seconds": round(time.time() - state.start_time, 2),
        "total_requests": state.request_count,
    }


# ─── Corpus Endpoints ───────────────────────────────────────────────────────

@app.get("/corpus/stats", response_model=CorpusStatsResponse, tags=["Corpus"])
async def corpus_statistics():
    stats = state.corpus.get_statistics()
    return CorpusStatsResponse(**stats)


@app.get("/corpus/domains", tags=["Corpus"])
async def list_domains():
    stats = state.corpus.get_statistics()
    return {"domains": list(stats["domains"].keys()), "count": len(stats["domains"])}


@app.get("/corpus/entries", tags=["Corpus"])
async def get_entries(
    domain: Optional[str] = Query(None, description="Filter by domain"),
    agent: Optional[str] = Query(None, description="Filter by agent relevance"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    if domain:
        entries = state.corpus.get_entries_by_domain(domain)
    elif agent:
        entries = state.corpus.get_entries_by_agent(agent)
    else:
        entries = state.corpus.entries

    total = len(entries)
    entries = entries[offset:offset + limit]

    return {
        "entries": [
            {
                "term": e.term,
                "domain": e.domain,
                "definition": e.definition,
                "aliases": e.aliases,
                "abbreviation": e.abbreviation,
                "related_terms": e.related_terms,
                "agent_relevance": e.agent_relevance,
                "context_sentences_count": len(e.context_sentences),
            }
            for e in entries
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.post("/corpus/search", tags=["Corpus"])
async def search_vocabulary(req: VocabSearchRequest):
    query = req.query.lower()
    results = []

    for entry in state.corpus.entries:
        score = 0
        if query in entry.term.lower():
            score += 10
        if query in entry.definition.lower():
            score += 5
        if any(query in a.lower() for a in entry.aliases):
            score += 8
        if entry.abbreviation and query == entry.abbreviation.lower():
            score += 15
        if any(query in s.lower() for s in entry.context_sentences):
            score += 2

        if req.domain and entry.domain != req.domain:
            continue

        if score > 0:
            results.append({"entry": {
                "term": entry.term,
                "domain": entry.domain,
                "definition": entry.definition,
                "aliases": entry.aliases,
                "abbreviation": entry.abbreviation,
            }, "relevance_score": score})

    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return {"results": results[:req.limit], "total_matches": len(results)}


@app.get("/corpus/abbreviations", tags=["Corpus"])
async def get_abbreviations():
    return {"abbreviations": state.corpus.get_abbreviation_map()}


# ─── Tokenization Endpoints ─────────────────────────────────────────────────

@app.post("/tokenize", response_model=TokenizeResponse, tags=["Tokenization"])
async def tokenize_text(req: TokenizeRequest):
    key = f"{req.tokenizer_type}_{req.agent or 'default'}"
    if key not in state.trained_tokenizers:
        raise HTTPException(
            status_code=400,
            detail=f"Tokenizer '{key}' not trained yet. Use POST /train first.",
        )
    trainer = state.trained_tokenizers[key]
    result = trainer.encode(req.text)

    return TokenizeResponse(
        tokens=result["tokens"],
        token_ids=result["ids"],
        num_tokens=len(result["tokens"]),
        tokenizer_type=req.tokenizer_type,
        agent=req.agent,
    )


@app.post("/tokenize/security", response_model=SecurityTokenizeResponse, tags=["Tokenization"])
async def security_tokenize(req: SecurityTokenizeRequest):
    tokens = state.security_tokenizer.tokenize(req.text)
    result = SecurityTokenizeResponse(
        tokens=[
            {
                "text": t.text,
                "type": t.token_type,
                "original": t.original,
                "start": t.start,
                "end": t.end,
                "normalized": t.normalized,
            }
            for t in tokens
        ],
        original_length=len(req.text),
        token_count=len(tokens),
    )

    if req.extract_iocs:
        iocs = state.security_tokenizer.extract_iocs(req.text)
        result.iocs = iocs

    return result


@app.post("/tokenize/batch", tags=["Tokenization"])
async def batch_tokenize(req: BatchTokenizeRequest):
    key = f"{req.tokenizer_type}_{req.agent or 'default'}"
    if key not in state.trained_tokenizers:
        raise HTTPException(status_code=400, detail=f"Tokenizer '{key}' not trained.")

    trainer = state.trained_tokenizers[key]
    results = []
    for text in req.texts:
        enc = trainer.encode(text)
        results.append({
            "text": text[:100],
            "tokens": enc["tokens"],
            "token_ids": enc["ids"],
            "num_tokens": len(enc["tokens"]),
        })

    return {"results": results, "tokenizer": key, "total_processed": len(results)}


# ─── Training Endpoints ─────────────────────────────────────────────────────

@app.post("/train", response_model=TrainResponse, tags=["Training"])
async def train_tokenizer(req: TrainRequest, background_tasks: BackgroundTasks):
    start = time.time()
    key = f"{req.tokenizer_type}_{req.agent or 'default'}"

    if req.agent:
        # Agent-specific training
        agents = state.agent_manager.list_agents()
        if req.agent not in agents:
            raise HTTPException(status_code=404, detail=f"Agent '{req.agent}' not found. Available: {agents}")

        corpus_lines = state.agent_manager.generate_agent_corpus(req.agent)
        trainer = TokenizerTrainer(
            tokenizer_type=req.tokenizer_type,
            vocab_size=req.vocab_size,
        )
        trainer.train_from_corpus(corpus_lines)
    else:
        # General training
        corpus_lines = state.corpus.get_training_corpus()
        if req.augment:
            corpus_lines = state.augmenter.augment_corpus(corpus_lines)

        trainer = TokenizerTrainer(
            tokenizer_type=req.tokenizer_type,
            vocab_size=req.vocab_size,
        )
        trainer.train_from_corpus(corpus_lines)

    state.trained_tokenizers[key] = trainer
    elapsed = time.time() - start

    return TrainResponse(
        status="completed",
        tokenizer_type=req.tokenizer_type,
        vocab_size=len(trainer.get_vocab()),
        agent=req.agent,
        training_time_seconds=round(elapsed, 3),
    )


@app.post("/train/all-agents", tags=["Training"])
async def train_all_agents():
    start = time.time()
    results = []

    for agent_name in state.agent_manager.list_agents():
        agent_start = time.time()
        profile = state.agent_manager.get_profile(agent_name)
        corpus_lines = state.agent_manager.generate_agent_corpus(agent_name)
        trainer = TokenizerTrainer(
            tokenizer_type=profile.tokenizer_type,
            vocab_size=profile.vocab_size,
        )
        trainer.train_from_corpus(corpus_lines)

        key = f"{profile.tokenizer_type}_{agent_name}"
        state.trained_tokenizers[key] = trainer

        results.append({
            "agent": agent_name,
            "tokenizer_type": profile.tokenizer_type,
            "vocab_size": len(trainer.get_vocab()),
            "training_time": round(time.time() - agent_start, 3),
        })

    return {
        "status": "completed",
        "agents_trained": len(results),
        "total_time_seconds": round(time.time() - start, 3),
        "results": results,
    }


@app.post("/train/compare", response_model=CompareResponse, tags=["Training"])
async def compare_tokenizers():
    corpus_lines = state.corpus.get_training_corpus()
    multi = MultiTokenizerTrainer()
    comparison = multi.compare_tokenizers(corpus_lines)

    # Store all trained tokenizers
    for name, trainer in multi.trainers.items():
        state.trained_tokenizers[f"{name}_default"] = trainer

    return CompareResponse(**comparison)


# ─── Evaluation Endpoints ────────────────────────────────────────────────────

@app.post("/evaluate", response_model=EvalResponse, tags=["Evaluation"])
async def evaluate_tokenizer(req: EvalRequest):
    key = f"{req.tokenizer_type}_{req.agent or 'default'}"
    if key not in state.trained_tokenizers:
        raise HTTPException(status_code=400, detail=f"Tokenizer '{key}' not trained.")

    trainer = state.trained_tokenizers[key]
    result = state.evaluator.evaluate_tokenizer(trainer, name=key)
    assessment = state.evaluator._assess_quality(result)

    return EvalResponse(
        tokenizer_name=result.tokenizer_name,
        vocab_size=result.vocab_size,
        oov_rate=result.oov_rate,
        coverage_rate=result.coverage_rate,
        avg_tokens_per_sentence=result.avg_tokens_per_sentence,
        compression_ratio=result.compression_ratio,
        domain_coverage=result.domain_coverage,
        quality_assessment=assessment,
    )


@app.get("/evaluate/report", tags=["Evaluation"])
async def full_evaluation_report():
    if not state.trained_tokenizers:
        raise HTTPException(status_code=400, detail="No tokenizers trained yet.")

    reports = {}
    for key, trainer in state.trained_tokenizers.items():
        report = state.evaluator.generate_eval_report(trainer, name=key)
        reports[key] = report

    return {"reports": reports, "total_tokenizers": len(reports)}


# ─── Agent Endpoints ─────────────────────────────────────────────────────────

@app.get("/agents", response_model=AgentListResponse, tags=["Agents"])
async def list_agents():
    agents = []
    for name in state.agent_manager.list_agents():
        profile = state.agent_manager.get_profile(name)
        agents.append({
            "name": profile.name,
            "display_name": profile.display_name,
            "vocab_size": profile.vocab_size,
            "tokenizer_type": profile.tokenizer_type,
            "primary_domains": profile.primary_domains,
        })
    return AgentListResponse(agents=agents)


@app.get("/agents/{agent_name}", response_model=AgentProfileResponse, tags=["Agents"])
async def get_agent_profile(agent_name: str):
    try:
        profile = state.agent_manager.get_profile(agent_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found.")

    return AgentProfileResponse(
        name=profile.name,
        display_name=profile.display_name,
        vocab_size=profile.vocab_size,
        tokenizer_type=profile.tokenizer_type,
        primary_domains=profile.primary_domains,
        secondary_domains=profile.secondary_domains,
        domain_weights=profile.domain_weights,
    )


@app.get("/agents/{agent_name}/corpus", tags=["Agents"])
async def get_agent_corpus(agent_name: str, limit: int = Query(100, ge=1, le=5000)):
    try:
        corpus = state.agent_manager.generate_agent_corpus(agent_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found.")

    return {
        "agent": agent_name,
        "corpus_lines": corpus[:limit],
        "total_lines": len(corpus),
    }


@app.get("/agents/{agent_name}/stats", tags=["Agents"])
async def get_agent_stats(agent_name: str):
    try:
        stats = state.agent_manager.get_agent_statistics(agent_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found.")
    return stats


# ─── Export Endpoints ────────────────────────────────────────────────────────

@app.post("/export/vocabulary", tags=["Export"])
async def export_vocabulary(req: ExportRequest):
    if req.format == "json":
        data = state.corpus.export_vocabulary_json()
        if req.domain:
            data = [e for e in data if e.get("domain") == req.domain]
        if req.agent:
            data = [e for e in data if req.agent in e.get("agent_relevance", [])]
        return {"format": "json", "entries": data, "count": len(data)}

    elif req.format == "txt":
        corpus = state.corpus.get_training_corpus()
        return {"format": "txt", "lines": corpus[:1000], "total_lines": len(corpus)}

    elif req.format == "csv":
        rows = []
        for e in state.corpus.entries:
            if req.domain and e.domain != req.domain:
                continue
            if req.agent and req.agent not in e.agent_relevance:
                continue
            rows.append({
                "term": e.term,
                "domain": e.domain,
                "definition": e.definition,
                "abbreviation": e.abbreviation or "",
                "aliases": "|".join(e.aliases),
                "agents": "|".join(e.agent_relevance),
            })
        return {"format": "csv", "rows": rows, "count": len(rows)}


@app.get("/export/training-corpus", tags=["Export"])
async def export_training_corpus(
    agent: Optional[str] = None,
    augment: bool = True,
    format: str = Query("txt", pattern="^(txt|jsonl)$"),
):
    if agent:
        corpus = state.agent_manager.generate_agent_corpus(agent)
    else:
        corpus = state.corpus.get_training_corpus()
        if augment:
            corpus = state.augmenter.augment_corpus(corpus)

    if format == "jsonl":
        lines = [json.dumps({"text": line}) for line in corpus]
        return {"format": "jsonl", "lines": lines[:2000], "total": len(lines)}

    return {"format": "txt", "lines": corpus[:2000], "total": len(corpus)}


@app.post("/export/tokenizer/{tokenizer_key}", tags=["Export"])
async def export_tokenizer(tokenizer_key: str):
    if tokenizer_key not in state.trained_tokenizers:
        raise HTTPException(status_code=404, detail=f"Tokenizer '{tokenizer_key}' not found.")

    trainer = state.trained_tokenizers[tokenizer_key]
    export_dir = Path(state.settings.engine.data_dir) / "models" / tokenizer_key
    export_dir.mkdir(parents=True, exist_ok=True)

    trainer.save(str(export_dir))
    return {
        "status": "exported",
        "tokenizer": tokenizer_key,
        "path": str(export_dir),
        "vocab_size": len(trainer.get_vocab()),
    }


# ─── IOC Extraction ─────────────────────────────────────────────────────────

@app.post("/ioc/extract", tags=["Security"])
async def extract_iocs(req: SecurityTokenizeRequest):
    iocs = state.security_tokenizer.extract_iocs(req.text)
    total = sum(len(v) for v in iocs.values())
    return {"iocs": iocs, "total_iocs": total}


@app.post("/ioc/normalize", tags=["Security"])
async def normalize_text(req: SecurityTokenizeRequest):
    normalized = state.security_tokenizer.normalize_text(req.text)
    return {"original": req.text, "normalized": normalized}


# ─── Metrics ─────────────────────────────────────────────────────────────────

@app.get("/metrics", tags=["System"])
async def prometheus_metrics():
    return {
        "engine_requests_total": state.request_count,
        "engine_uptime_seconds": round(time.time() - state.start_time, 2),
        "trained_tokenizers_count": len(state.trained_tokenizers),
        "corpus_entries_total": len(state.corpus.entries) if state.corpus else 0,
        "training_tasks_active": len([t for t in state.training_tasks.values() if t.get("status") == "running"]),
    }


# ─── Error Handlers ─────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )
