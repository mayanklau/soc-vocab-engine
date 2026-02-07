# SOC Vocabulary Engine - API Reference

## Base URL

```
http://localhost:8600
```

## Authentication

No authentication required for local deployment. For production, configure API keys via environment variables.

## Endpoints

### Health & Status

#### `GET /health`
Returns engine health status and uptime.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "uptime_seconds": 3600.5,
  "timestamp": "2025-01-15T10:30:00Z"
}
```

---

### Corpus

#### `GET /corpus/stats`
Returns corpus statistics including entry counts, domain breakdown, and agent coverage.

**Response:**
```json
{
  "total_entries": 1050,
  "domains": {
    "mitre_attack": 120,
    "network_security": 55,
    "endpoint_security": 52
  },
  "agents": {
    "detection": 280,
    "triage": 220
  },
  "total_aliases": 450,
  "total_context_sentences": 3200
}
```

#### `GET /corpus/domains`
Lists all available security domains.

#### `GET /corpus/entries?domain={domain}&agent={agent}&limit={limit}`
Returns vocabulary entries filtered by domain and/or agent.

**Query Parameters:**
- `domain` (optional): Filter by security domain
- `agent` (optional): Filter by agent relevance
- `limit` (optional, default: 100): Maximum entries to return

---

### Tokenization

#### `POST /tokenize`
Tokenize text using a specified algorithm.

**Request:**
```json
{
  "text": "The SIEM detected a brute force attack from 192.168.1.100",
  "agent": "detection",
  "tokenizer_type": "bpe"
}
```

**Response:**
```json
{
  "tokens": [108, 2045, 339, 1567, 42, 890, 1234, 567],
  "decoded": "The SIEM detected a brute force attack from 192.168.1.100",
  "token_count": 8,
  "token_strings": ["The", "SIEM", "detected", "a", "brute", "force", "attack", "from", "[IP_ADDR]"]
}
```

#### `POST /tokenize/security`
Tokenize with security-aware pre-processing (IOC extraction).

**Request:**
```json
{
  "text": "Alert: IP 203.0.113.42 matched CVE-2021-44228. Hash: d41d8cd98f00b204e9800998ecf8427e"
}
```

**Response:**
```json
{
  "tokens": [...],
  "security_tokens": [
    {"text": "[IP_ADDR]", "token_type": "ipv4_address", "original": "203.0.113.42"},
    {"text": "[CVE_ID]", "token_type": "cve_id", "original": "CVE-2021-44228"},
    {"text": "[HASH_MD5]", "token_type": "md5_hash", "original": "d41d8cd98f00b204e9800998ecf8427e"}
  ],
  "ioc_count": 3
}
```

---

### Training

#### `POST /train`
Train a new tokenizer on the cybersecurity corpus.

**Request:**
```json
{
  "algorithm": "bpe",
  "vocab_size": 52000,
  "agent": "detection",
  "augment": true
}
```

**Response:**
```json
{
  "status": "training_complete",
  "algorithm": "bpe",
  "vocab_size": 52000,
  "training_samples": 15000,
  "duration_seconds": 12.5,
  "model_path": "data/models/detection_bpe_52k.json"
}
```

#### `POST /train/compare`
Train all algorithms and compare results.

**Request:**
```json
{
  "vocab_size": 50000,
  "test_sentence": "The EDR detected credential dumping via Mimikatz"
}
```

---

### Evaluation

#### `POST /evaluate`
Evaluate a trained tokenizer against test data.

**Request:**
```json
{
  "tokenizer_name": "detection_bpe_52k",
  "test_domain": "network_security"
}
```

**Response:**
```json
{
  "tokenizer_name": "detection_bpe_52k",
  "vocab_size": 52000,
  "oov_rate": 0.015,
  "coverage_rate": 0.985,
  "compression_ratio": 3.2,
  "avg_token_length": 4.5,
  "quality_assessment": {
    "rating": "EXCELLENT",
    "issues": [],
    "recommendations": []
  }
}
```

---

### Agents

#### `GET /agents`
List all available agent profiles.

#### `GET /agents/{agent_name}`
Get detailed profile for a specific agent.

#### `POST /agents/{agent_name}/train`
Train a tokenizer for a specific agent.

#### `GET /agents/{agent_name}/corpus`
Export the training corpus for a specific agent.

---

### Chatbot

#### `POST /chatbot/classify`
Classify user intent from text input.

**Request:**
```json
{
  "text": "show me critical alerts from the last 24 hours"
}
```

**Response:**
```json
{
  "intents": [
    {"intent": "alert_query", "confidence": 0.85},
    {"intent": "metric_request", "confidence": 0.30}
  ],
  "entities": [
    {"entity_type": "severity", "value": "critical"},
    {"entity_type": "timeframe", "value": "24 hours"}
  ]
}
```

#### `POST /chatbot/extract`
Extract security entities from text.

#### `GET /chatbot/stats`
Get chatbot vocabulary statistics.

---

### Metrics

#### `GET /metrics`
Prometheus-format metrics endpoint (port 9600).

## Error Responses

All errors follow this format:
```json
{
  "detail": "Error description",
  "status_code": 400
}
```

| Code | Description |
|------|-------------|
| 400 | Invalid request parameters |
| 404 | Resource not found |
| 422 | Validation error |
| 429 | Rate limit exceeded |
| 500 | Internal server error |
