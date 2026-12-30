# Tri-Core AI

[English](README.md) | [简体中文](README_CN.md)

**A lightweight, cost-efficient heterogeneous multi-agent orchestration engine** featuring Eco/Deep dual-mode routing, EMA-based dynamic weights with hysteresis sleep, and intent-gated cold/hot memory.

Tri-Core AI is designed to cut expensive flagship LLM **output token** costs by **60%–75%** on routine tasks while preserving frontier-level reasoning quality, without deploying heavy external vector databases or complex agent frameworks.

---

## Key Features

- **1-Strong + 2-Weak Eco Funnel (Output Token Optimization)**
  - **Fast Path:** Simple queries are handled directly by a cost-effective sub-core (`sub_a`) with **0 main-core tokens**.
  - **Skeleton + Expansion:** Complex queries invoke the flagship `main` core only for a compact reasoning skeleton (`≤400` words), which `sub_a` streams and expands.
  - **Deep Mode:** One-click parallel consultation across active heterogeneous cores with timeout isolation and main-core synthesis.
- **Anti-Bias Dynamic Weight Engine & Hysteresis Sleep**
  - Evaluates sub-cores across 4 scenarios (`code`, `fact`, `writing`, `general`) using a 3-dimensional incremental score:
    `S = 0.4 × Blind-Spot Coverage + 0.4 × Accuracy + 0.2 × Adoption Rate`
  - Smoothly updates routing weights via an EMA formula with mean-reversion anchor:
    `W(t+1) = (1 - α - γ)W(t) + αS(t) + γW_base`
  - **30/40 Hysteresis Sleep:** Sub-cores dropping below `30` auto-sleep (skipping API calls to save cost) and wake up at `≥40` or upon scenario switch.
- **Intent-Gated Async Historian & Cold/Hot Memory (SQLite WAL)**
  - **Hot Memory:** A lightweight sub-core (`sub_b`) asynchronously maintains a 6-field structured JSON state (`meta`, `profile`, `decisions`, `exact_entities`, `open_loops`, `timeline_index`) after responses complete.
  - **Zero-Cost Noise Gating:** Casual chitchat is filtered by the pre-router (`record_memory: false`)—0 historian tokens, 0 memory pollution.
  - **Cold Memory Recall:** Full raw turns are stored in SQLite WAL and retrieved precisely by `turn_id` when needed.
- **Engineering Safety & Observability**
  - **DelimiterStreamFilter:** Sliding-tail SSE filter that cleanly strips split `===EVAL_JSON===` evaluation tags during streaming.
  - **Real-Time Cost Comparison:** Live billing comparing actual spend against a simulated single-flagship snowball baseline.
  - **Declarative JSON Plugins:** Slash-command (`/`) templates with zero server-side arbitrary code execution.

---

## Architecture Overview

```text
Web UI (SSE Streaming · Eco/Deep Switch · 3-State Memory Gate · Live Billing)
   │
   ▼
Pre-Router & Intent Gate (sub_b) ──► Eco Funnel (Fast Path / Skeleton+Expand)
   │                                  └─► Deep Mode (Parallel Heterogeneous Cores)
   ├──► Async Historian (gated)             │
   │         │                              ▼
   │         ▼                     DelimiterStreamFilter (strips ===EVAL_JSON===)
   │    SQLite WAL                          │
   │  (Hot JSON / Cold Turns)               ▼
   └──────────────────────────► WeightEngine (EMA + 30/40 Hysteresis Sleep)
```

> Inspired by concepts from [FrugalGPT](https://github.com/stanford-futuredata/FrugalGPT), [RouteLLM](https://github.com/lm-sys/RouteLLM), MoA, and [Letta (MemGPT)](https://github.com/letta-ai/letta), distilled into a minimal FastAPI + SQLite stack.

---

## Quick Start

### 1. Install Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and fill in your provider keys (supports OpenAI, DeepSeek, Qwen, and any OpenAI-compatible endpoint). **Never commit `.env` to Git.**

### 3. Run the Server
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser.

### 4. Run Tests & Benchmarks
```bash
# Offline smoke tests (no API cost)
pytest -v -s test_smoke.py

# Benchmark script (use --mode live for real API evaluation)
python eval_benchmark.py --mode mock
```

---

## Docker Deployment
```bash
docker build -t tricore-ai .
docker run -d -p 80:8000 --env-file .env tricore-ai
```

## License
MIT
