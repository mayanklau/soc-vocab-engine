# SOC Vocabulary Engine v1.0.0

**Enterprise Cybersecurity NLP Training Platform for Agentic SOC Systems**

A production-grade vocabulary and tokenizer engine purpose-built for training Small Language Models (SLMs) that power AI-driven Security Operations Centers. Generates domain-specific corpora, trains security-aware tokenizers, manages agent-specific vocabulary profiles, and provides chatbot intent classification — all optimized for cybersecurity operations.

---

## Why SOC Vocabulary Engine?

Generic NLP tokenizers fragment critical security tokens like `CVE-2024-21762`, `192.168.1.0/24`, and `T1059.001` into meaningless subwords. SOC Vocabulary Engine solves this by:

- **Preserving security-critical tokens** — IPs, hashes, CVEs, MITRE ATT&CK IDs, and 20+ IOC patterns stay intact during tokenization
- **Training domain-specific tokenizers** — BPE, WordPiece, and Unigram algorithms trained on 1,000+ curated cybersecurity vocabulary entries across 20+ security domains
- **Powering specialized agents** — 10 pre-built agent vocabulary profiles (Detection, Triage, Threat Intel, Investigation, Response, Hunting, Forensics, Compliance, Orchestrator, Chatbot) with role-specific terminology
- **Enabling chatbot intelligence** — 15 intent categories with entity extraction for natural language SOC interaction

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                  SOC Vocabulary Engine               │
├──────────┬──────────┬──────────┬──────────┬─────────┤
│  Corpus  │Tokenizers│  Agents  │ Chatbot  │  Eval   │
│ Generator│ Trainer  │  Vocab   │ Manager  │ Engine  │
├──────────┴──────────┴──────────┴──────────┴─────────┤
│              Core Configuration Layer                │
├──────────┬──────────┬───────────────────────────────┤
│ REST API │   CLI    │     Utilities & Logging        │
└──────────┴──────────┴───────────────────────────────┘
```

### Module Breakdown

| Module | Purpose | Key Classes |
|--------|---------|-------------|
| `corpus` | Generate & augment cybersecurity training corpora | `CybersecurityCorpus`, `CorpusAugmenter` |
| `tokenizers` | Train security-aware tokenizers (BPE/WordPiece/Unigram) | `TokenizerTrainer`, `MultiTokenizerTrainer`, `SecurityPreTokenizer` |
| `agents` | Manage per-agent vocabulary profiles | `AgentVocabProfile`, `AgentVocabManager` |
| `chatbot` | Intent classification & entity extraction | `ChatbotVocabManager` |
| `evaluation` | Measure vocabulary quality & coverage | `VocabEvaluator` |
| `api` | REST service with 20+ endpoints | `create_app()` |
| `cli` | Command-line interface | Click-based CLI |
| `utils` | Logging, file I/O, text helpers | `SecurityEventLogger`, file utilities |

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip or Poetry

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/soc-vocab-engine.git
cd soc-vocab-engine

# Install in development mode
pip install -e ".[dev]"

# Or with pip directly
pip install -r requirements.txt  # if generated from pyproject.toml
```

### Basic Usage

#### 1. Generate a Cybersecurity Corpus

```python
from src.corpus import CybersecurityCorpus

corpus = CybersecurityCorpus()
lines = corpus.generate_full_corpus()
print(f"Generated {len(lines)} training lines")

# Export to file
corpus.export_corpus("data/corpora/security_corpus.txt")

# Get structured vocabulary
vocab = corpus.get_vocabulary_entries()
print(f"Vocabulary: {len(vocab)} entries across {len(set(e.domain for e in vocab))} domains")
```

#### 2. Train Security-Aware Tokenizers

```python
from src.tokenizers import TokenizerTrainer, MultiTokenizerTrainer

# Single tokenizer
trainer = TokenizerTrainer(algorithm="bpe", vocab_size=8000)
trainer.train(corpus_lines=lines)
tokens = trainer.tokenize("Detected CVE-2024-21762 exploitation from 10.0.0.1")
print(tokens)  # CVE-2024-21762 preserved as single token

# Compare all algorithms
multi = MultiTokenizerTrainer(vocab_size=8000)
results = multi.train_all(corpus_lines=lines)
comparison = multi.compare_tokenizers("APT29 used T1059.001 for initial access")
```

#### 3. Configure Agent Vocabulary Profiles

```python
from src.agents import AgentVocabManager

manager = AgentVocabManager()
profiles = manager.create_default_profiles()

# Get detection agent's vocabulary
detection = manager.get_profile("detection_agent")
print(f"Detection agent: {len(detection.domain_terms)} domain terms")
print(f"Priority patterns: {detection.priority_patterns}")

# Export all agent configs
manager.export_all_profiles("data/vocabularies/")
```

#### 4. Chatbot Intent Classification

```python
from src.chatbot import ChatbotVocabManager

chatbot = ChatbotVocabManager()

# Classify user intent
result = chatbot.classify_intent("Show me critical alerts from the last hour")
print(f"Intent: {result['intent']} (confidence: {result['confidence']:.2f})")

# Extract security entities
entities = chatbot.extract_entities("Investigate IP 192.168.1.100 for CVE-2024-1234")
print(f"Found: {[(e.entity_type, e.value) for e in entities]}")

# Generate training data for fine-tuning
training_data = chatbot.get_training_corpus()
```

#### 5. Evaluate Vocabulary Quality

```python
from src.evaluation import VocabEvaluator

evaluator = VocabEvaluator()
result = evaluator.evaluate(
    vocabulary=vocab,
    corpus_lines=lines,
    test_samples=[
        "Ransomware encrypted files using AES-256",
        "SIEM alert: brute force from 10.0.0.0/8",
        "MITRE ATT&CK T1566.001 phishing detected",
    ]
)
print(f"Coverage: {result.coverage_score:.2%}")
print(f"Quality: {result.quality_score:.2%}")
print(f"Overall: {result.overall_score:.2%}")
```

---

## CLI Reference

```bash
# Generate corpus
soc-vocab corpus generate --output data/corpora/full_corpus.txt --domains all

# Train tokenizers
soc-vocab tokenizer train --algorithm bpe --vocab-size 8000 --corpus data/corpora/full_corpus.txt

# Compare tokenizer algorithms
soc-vocab tokenizer compare --vocab-size 8000 --corpus data/corpora/full_corpus.txt

# Manage agent profiles
soc-vocab agents create --all --output data/vocabularies/
soc-vocab agents show --agent detection_agent

# Chatbot operations
soc-vocab chatbot classify "Show critical alerts from last 24 hours"
soc-vocab chatbot extract-entities "Check IP 10.0.0.1 for CVE-2024-5678"
soc-vocab chatbot export-config --output data/chatbot_config.json

# Run evaluation
soc-vocab evaluate --corpus data/corpora/full_corpus.txt --report data/eval_report.json

# Start API server
soc-vocab serve --host 0.0.0.0 --port 8600 --workers 4
```

---

## REST API

Start the API server:

```bash
soc-vocab serve --port 8600
# Or directly:
uvicorn src.api.service:app --host 0.0.0.0 --port 8600
```

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/corpus/generate` | Generate training corpus |
| `POST` | `/api/v1/tokenize` | Tokenize text with security awareness |
| `POST` | `/api/v1/tokenizer/train` | Train a new tokenizer |
| `GET` | `/api/v1/agents` | List all agent profiles |
| `GET` | `/api/v1/agents/{name}` | Get specific agent vocabulary |
| `POST` | `/api/v1/chatbot/classify` | Classify user intent |
| `POST` | `/api/v1/chatbot/entities` | Extract security entities |
| `POST` | `/api/v1/evaluate` | Run vocabulary evaluation |
| `GET` | `/api/v1/metrics` | Prometheus metrics |

See [docs/API_REFERENCE.md](docs/API_REFERENCE.md) for complete documentation with request/response examples.

---

## Docker Deployment

### Quick Deploy

```bash
# Build and run with Docker Compose
docker compose up -d

# Services:
#   vocab-engine  → http://localhost:8600 (API)
#   redis         → localhost:6379 (caching)
#   prometheus    → http://localhost:9090 (metrics)
```

### Standalone Docker

```bash
docker build -t soc-vocab-engine:1.0.0 .
docker run -p 8600:8600 -p 9600:9600 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  soc-vocab-engine:1.0.0
```

---

## Security Domains Covered

The corpus engine generates vocabulary across 20+ cybersecurity domains:

| Domain | Entries | Examples |
|--------|---------|----------|
| Network Security | 80+ | Firewall rules, IDS/IPS, DDoS mitigation, packet analysis |
| Endpoint Security | 70+ | EDR, malware analysis, process injection, rootkits |
| Threat Intelligence | 65+ | STIX/TAXII, threat actors (APT28/29/41), diamond model |
| SIEM & Log Analysis | 60+ | Log correlation, OCSF normalization, alert triage |
| Incident Response | 55+ | Containment, eradication, forensic preservation |
| Identity & Access | 50+ | IAM, MFA bypass, Kerberoasting, privilege escalation |
| Cloud Security | 60+ | CSPM, CWPP, container security, serverless threats |
| Vulnerability Management | 50+ | CVSS scoring, patch management, exploit chains |
| MITRE ATT&CK | 80+ | All 14 tactics, 200+ technique references |
| Compliance & GRC | 50+ | NIST CSF, SOC 2, ISO 27001, PCI DSS, GDPR |
| Malware Analysis | 55+ | Reverse engineering, sandboxing, behavioral analysis |
| Email Security | 40+ | Phishing, BEC, DMARC/DKIM/SPF, attachment analysis |
| Data Loss Prevention | 35+ | Classification, exfiltration detection, DRM |
| Forensics | 45+ | Disk imaging, memory forensics, timeline analysis |
| Deception Technology | 25+ | Honeypots, honeytokens, decoy systems |
| Zero Trust | 30+ | Microsegmentation, continuous verification, ZTNA |
| IoT/OT Security | 35+ | SCADA, ICS protocols, firmware analysis |
| Application Security | 40+ | OWASP Top 10, SAST/DAST, WAF rules |
| Cryptography | 30+ | PKI, key management, post-quantum algorithms |
| Threat Hunting | 40+ | Hypothesis-driven hunting, anomaly detection, baselining |

---

## Agent Vocabulary Profiles

Each agent profile includes domain-specific terms, priority IOC patterns, action verbs, and context vocabulary tailored to its SOC function:

| Agent | Role | Vocab Size | Key Capabilities |
|-------|------|-----------|------------------|
| Detection Agent | Real-time alert generation | 200+ terms | Signature matching, anomaly detection, correlation rules |
| Triage Agent | Alert prioritization | 180+ terms | Severity scoring, deduplication, enrichment |
| Threat Intel Agent | Intelligence analysis | 220+ terms | STIX/TAXII processing, actor profiling, IOC correlation |
| Investigation Agent | Deep-dive analysis | 200+ terms | Root cause analysis, timeline reconstruction, evidence chain |
| Response Agent | Automated remediation | 190+ terms | Containment actions, playbook execution, rollback procedures |
| Hunting Agent | Proactive threat search | 210+ terms | Hypothesis generation, anomaly hunting, behavioral analysis |
| Forensics Agent | Digital evidence analysis | 180+ terms | Disk/memory forensics, artifact recovery, chain of custody |
| Compliance Agent | Regulatory monitoring | 160+ terms | Framework mapping, audit trail, policy enforcement |
| Orchestrator Agent | Workflow coordination | 170+ terms | Agent delegation, priority scheduling, escalation management |
| Chatbot Agent | Natural language interface | 250+ terms | Intent classification, entity extraction, response generation |

---

## Bead Memory Integration

SOC Vocabulary Engine is designed to integrate with Bead Memory systems for attack chain correlation. The vocabulary profiles include:

- **Temporal markers** for sequencing attack stages
- **Connector phrases** for linking related events across agents
- **Correlation vocabulary** for building attack narratives
- **Context windows** optimized for memory retrieval patterns

---

## Project Structure

```
soc-vocab-engine/
├── configs/
│   ├── engine_config.yaml      # Master configuration (212 lines)
│   └── prometheus.yml          # Metrics scrape config
├── data/
│   ├── corpora/                # Generated training corpora
│   ├── vocabularies/           # Agent vocabulary exports
│   ├── models/                 # Trained tokenizer models
│   └── embeddings/             # Vector embeddings cache
├── docs/
│   ├── ARCHITECTURE.md         # System architecture & design
│   └── API_REFERENCE.md        # REST API documentation
├── scripts/
│   ├── quick_start.py          # Interactive demo script
│   └── export_all.py           # Bulk artifact export
├── src/
│   ├── __init__.py             # Package root (version, metadata)
│   ├── agents/                 # Agent vocabulary profiles
│   │   ├── __init__.py
│   │   └── profile_manager.py  # AgentVocabProfile, AgentVocabManager
│   ├── api/                    # REST API service
│   │   ├── __init__.py
│   │   └── service.py          # FastAPI app with 20+ endpoints
│   ├── chatbot/                # Chatbot vocabulary & intent
│   │   ├── __init__.py
│   │   └── vocab_manager.py    # ChatbotVocabManager (15 intents)
│   ├── cli.py                  # Click-based CLI interface
│   ├── core/                   # Configuration & settings
│   │   ├── __init__.py
│   │   └── config.py           # EngineSettings, TokenizerConfig
│   ├── corpus/                 # Corpus generation & augmentation
│   │   ├── __init__.py
│   │   ├── augmentation.py     # CorpusAugmenter
│   │   └── cybersecurity_corpus.py  # 1,000+ vocab entries
│   ├── evaluation/             # Quality metrics & scoring
│   │   ├── __init__.py
│   │   └── evaluator.py        # VocabEvaluator
│   ├── tokenizers/             # Tokenizer training & inference
│   │   ├── __init__.py
│   │   ├── security_tokenizer.py  # SecurityPreTokenizer
│   │   └── trainer.py          # TokenizerTrainer, MultiTokenizerTrainer
│   └── utils/                  # Shared utilities
│       ├── __init__.py
│       ├── file_utils.py       # File I/O, compression, checksums
│       ├── helpers.py          # Text processing, validation
│       └── logging.py          # Structured security logging
├── tests/                      # 80+ unit tests
│   ├── __init__.py
│   ├── conftest.py             # Shared fixtures
│   ├── test_agents.py
│   ├── test_chatbot.py
│   ├── test_config_api.py
│   ├── test_corpus.py
│   ├── test_evaluation.py
│   ├── test_tokenizers.py
│   └── test_utils.py
├── .env.example                # Environment variable template
├── .gitignore
├── docker-compose.yml          # Multi-service deployment
├── Dockerfile                  # Multi-stage production build
├── pyproject.toml              # Package metadata & dependencies
└── README.md                   # This file
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# Run specific module tests
pytest tests/test_corpus.py -v
pytest tests/test_tokenizers.py -v
pytest tests/test_chatbot.py -v

# Run quick smoke test
pytest tests/ -v -k "test_corpus_generation or test_tokenizer_train or test_intent"
```

---

## Configuration

The engine is configured via `configs/engine_config.yaml` and environment variables:

```yaml
# Key configuration sections
engine:
  name: "SOC Vocabulary Engine"
  version: "1.0.0"
  
corpus:
  min_entries_per_domain: 20
  enable_augmentation: true
  
tokenizer:
  default_algorithm: "bpe"
  vocab_size: 8000
  min_frequency: 2
  
agents:
  enable_all_profiles: true
  
api:
  host: "0.0.0.0"
  port: 8600
  workers: 4
```

Environment variables (see `.env.example`):

```bash
LOG_LEVEL=INFO
DATA_DIR=./data
API_HOST=0.0.0.0
API_PORT=8600
REDIS_URL=redis://localhost:6379
METRICS_PORT=9600
```

---

## Integration with Agentic SOC

SOC Vocabulary Engine produces artifacts consumed by downstream agentic SOC components:

```
SOC Vocabulary Engine
    │
    ├─→ Trained Tokenizers (.json) → Custom SLM Training Pipelines
    │
    ├─→ Agent Vocabularies (.json) → Agent Initialization & Prompt Engineering
    │
    ├─→ Chatbot Config (.json) → SOC Chatbot Intent Router
    │
    ├─→ Training Corpus (.txt) → Fine-tuning Data for Security SLMs
    │
    └─→ Evaluation Reports (.json) → Quality Gates in CI/CD Pipelines
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-domain`)
3. Add tests for new functionality
4. Ensure all tests pass (`pytest tests/ -v`)
5. Submit a pull request

---

## License

Proprietary — All rights reserved.

---

## Acknowledgments

Built for enterprise SOC teams deploying AI-powered security operations with custom Small Language Models and multi-agent architectures.

**SOC Vocabulary Engine v1.0.0** — *Precision vocabulary for security intelligence.*
