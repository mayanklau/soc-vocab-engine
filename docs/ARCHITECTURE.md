# SOC Vocabulary Engine - Architecture

## System Overview

The SOC Vocabulary Engine is an enterprise platform for training cybersecurity-specific vocabularies and tokenizers for Security Operations Center (SOC) AI agents and chatbots.

```
┌──────────────────────────────────────────────────────────────────┐
│                    SOC Vocabulary Engine v1.0.0                   │
├──────────────┬──────────────┬──────────────┬─────────────────────┤
│  REST API    │  CLI         │  Scripts     │  Chatbot Module     │
│  (FastAPI)   │  (Click)     │  (Python)    │  (Intent/Entity)    │
├──────────────┴──────────────┴──────────────┴─────────────────────┤
│                      Agent Profile Manager                       │
│  Detection │ Triage │ ThreatIntel │ Investigation │ Response     │
│  Hunting   │ Forensics │ Compliance │ Orchestrator │ Chatbot     │
├──────────────────────────────────────────────────────────────────┤
│                     Tokenizer Training Engine                    │
│  BPE (HuggingFace) │ WordPiece │ Unigram │ Security Pre-Tokenizer│
├──────────────────────────────────────────────────────────────────┤
│                     Corpus Generation Layer                      │
│  CybersecurityCorpus │ CorpusAugmenter │ Domain Weighting       │
├──────────────────────────────────────────────────────────────────┤
│                     Evaluation Engine                            │
│  OOV Analysis │ Coverage Metrics │ Compression │ Quality Rating  │
├──────────────────────────────────────────────────────────────────┤
│                     Infrastructure                               │
│  Config (YAML/ENV) │ Logging (structlog) │ Redis │ Prometheus    │
└──────────────────────────────────────────────────────────────────┘
```

## Module Architecture

### Core (`src/core/`)
- **config.py** - Pydantic-based configuration with YAML + environment variable support. Singleton pattern for global settings access.

### Corpus (`src/corpus/`)
- **cybersecurity_corpus.py** - 1,000+ curated vocabulary entries spanning 20+ security domains including MITRE ATT&CK (all 14 tactics), OCSF normalization, and full network protocol coverage.
- **augmentation.py** - Synonym replacement, abbreviation expansion/contraction, case variation, and template-based sentence generation with SOC-specific variables.

### Tokenizers (`src/tokenizers/`)
- **trainer.py** - Multi-algorithm tokenizer training (BPE, WordPiece, Unigram) with 40+ security-specific special tokens. Includes comparison and best-fit selection.
- **security_tokenizer.py** - Pre-tokenizer with 20+ compiled regex patterns for IOC recognition (IPs, hashes, CVEs, MITRE IDs, domains, URLs, file paths, registry keys, etc.).

### Agents (`src/agents/`)
- **profile_manager.py** - 10 predefined agent vocabulary profiles with domain weighting, custom term injection, and per-agent tokenizer training. Each agent targets specific security domains with configurable vocabulary sizes (35K-45K).

### Chatbot (`src/chatbot/`)
- **vocab_manager.py** - 15 intent categories with conversation templates, entity extraction (20+ patterns), response vocabulary, and intent classification for SOC chatbot operations.

### Evaluation (`src/evaluation/`)
- **evaluator.py** - Comprehensive metrics: OOV rate, coverage rate, compression ratio, domain-specific coverage, multi-tokenizer comparison, and quality assessment with thresholds.

### API (`src/api/`)
- **service.py** - FastAPI REST service with endpoints for health, corpus stats, tokenization, training, evaluation, and agent management. CORS, rate limiting, and Prometheus metrics.

### Utilities (`src/utils/`)
- **logging.py** - Structured logging with security event tracking.
- **file_utils.py** - Atomic file I/O, checksums, compression, manifests.
- **helpers.py** - Text normalization, IOC validation, statistics, deduplication.

## Data Flow

```
Raw Security Knowledge
        │
        ▼
┌─────────────────┐     ┌──────────────────┐
│ Cybersecurity   │────▶│ Corpus           │
│ Corpus (1000+)  │     │ Augmenter        │
└─────────────────┘     └────────┬─────────┘
                                 │
                    ┌────────────┼────────────┐
                    ▼            ▼            ▼
            ┌──────────┐ ┌──────────┐ ┌──────────┐
            │ Agent    │ │ Agent    │ │ Chatbot  │
            │ Corpus   │ │ Corpus   │ │ Corpus   │
            │(weighted)│ │(weighted)│ │(intents) │
            └────┬─────┘ └────┬─────┘ └────┬─────┘
                 │            │            │
                 ▼            ▼            ▼
            ┌──────────────────────────────────┐
            │    Security Pre-Tokenizer        │
            │    (IOC Pattern Recognition)     │
            └───────────────┬──────────────────┘
                            │
                 ┌──────────┼──────────┐
                 ▼          ▼          ▼
            ┌────────┐ ┌────────┐ ┌────────┐
            │  BPE   │ │WordPce │ │Unigram │
            └───┬────┘ └───┬────┘ └───┬────┘
                │          │          │
                ▼          ▼          ▼
            ┌──────────────────────────────────┐
            │      Evaluation Engine            │
            │  OOV │ Coverage │ Quality Rating  │
            └──────────────────────────────────┘
```

## Security Domain Coverage

| Domain | Entries | Key Concepts |
|--------|---------|--------------|
| MITRE ATT&CK | 100+ | 14 tactics, techniques, sub-techniques |
| Network Security | 50+ | IDS/IPS, firewall, DPI, ZTNA, WAF |
| Endpoint Security | 50+ | EDR/XDR, AV, HIDS, process injection |
| Cloud Security | 40+ | CNAPP, CSPM, CWPP, CIEM, CASB |
| Identity Security | 40+ | IAM, PAM, MFA, SSO, Kerberos |
| Threat Intelligence | 40+ | IOC, TTP, STIX/TAXII, Diamond Model |
| Incident Response | 30+ | Containment, eradication, MTTD/MTTR |
| SIEM/SOAR | 30+ | Correlation, detection engineering |
| Vulnerability Mgmt | 25+ | CVE, CVSS, EPSS, KEV catalog |
| Compliance | 25+ | NIST, ISO 27001, SOC 2, PCI DSS |
| Digital Forensics | 30+ | Disk/memory imaging, Volatility |
| Malware Analysis | 30+ | Static/dynamic, sandbox, RE |
| OCSF | 20+ | 6 categories, event classes |
| Application Security | 20+ | OWASP Top 10, SQLi, XSS |
