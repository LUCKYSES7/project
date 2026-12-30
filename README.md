# Tri-Code (Tri-Core AI)

**English** | [简体中文](README_CN.md)

**Tri-Code** is a lightweight, cost-transparent **heterogeneous multi-agent LLM orchestration system** with tiered hot/cold memory, dynamic routing weights, and a zero-build dark web console.

Instead of sending every prompt—and an ever-growing conversation history—to one expensive flagship model, Tri-Code coordinates **three heterogeneous cores** (**Main** + **Sub-A** + **Sub-B**) so routine tasks run on fast, low-cost models while complex reasoning escalates automatically to the flagship core.

---

## How It Works at a Glance

| Mode / Route | Trigger | Execution Flow | Cost & Quality Impact |
| --- | --- | --- | --- |
| **Eco · Fast Path** (`fast_path_sub_a`) | Routine / straightforward tasks | Sub-A streams directly; Main core is skipped (`0` main cost) | Up to ~85%+ cost savings vs. single flagship |
| **Eco · Skeleton + Expand** (`skeleton_fill`) | Complex tasks (controlled by `eco_profile`) | Main outputs a compact reasoning skeleton; Sub-A expands & streams | Flagship logic at a fraction of output token cost |
| **Eco · Self-Check Upgrade** (`auto_upgrade_main`) | Sub-A shows low confidence or unclosed code blocks | Automatically upgrades to Main to re-answer & penalizes Sub-A weight | Prevents low-quality answers before user complains |
| **Eco · Negative Fallback** (`main_fallback`) | User flags an incorrect/unsatisfactory reply | Main takes over directly & penalizes Sub-A weight (`-10`) | Automatic recovery with weight adaptation |
| **Deep · Parallel Consultation** (`deep_parallel`) | High-stakes reasoning / debugging | Active sub-cores run in parallel (isolated timeout); Main synthesizes & scores them via hidden `===EVAL_JSON===` | Multi-perspective verification + EMA weight evolution |

---

## Key Features

- **In-Page 3-Core API Key Auto-Detection (No CLI Required)**: Paste any API key (DeepSeek, OpenAI / custom relay, Qwen, Kimi/Moonshot, Gemini) into the 3-row modal for `main`, `sub_a`, and `sub_b`—Tri-Code probes `/models` live, identifies the provider, and fills in recommended models automatically.
- **Adjustable Cost-Saving Profile (`eco_profile`)**: Switch live between `Extreme Save`, `Balanced`, and `Safe` to control when tasks escalate to the Main core.
- **Dynamic Routing Weight Matrix + Hysteresis Sleep/Wake (`weight_engine.py`)**: Tracks per-scenario weights (`logic_code`, `fact_analysis`, `creative_copy`, `general`) using anchor-regressed EMA; underperforming sub-cores sleep below `30` (skipped in Deep mode) and wake at `>= 40`, on scenario switch, or after cooldown.
- **Tiered Hot/Cold Memory + Field Read-Only Locks (`storage.py`, `orchestrator.py`)**:
  - **Cold memory** stores every raw turn in SQLite (WAL mode) at zero API cost and supports exact `turn_id` recall.
  - **Hot memory** maintains a compact 6-section JSON state (`meta`, `profile`, `decisions`, `exact_entities`, `open_loops`, `timeline_index`) with intent-gated updates (`Auto` / `Force` / `Skip`) and per-field 🔒 read-only locks to prevent background overwrites.
- **Session Budget Guard & Transparent Cost Comparison**: Set a per-session budget cap (¥) with `80%` yellow warning and `100%` automatic Eco-mode lock; live billing compares actual multi-core spend against a traditional single-main snowball context baseline.
- **Optional Prompt Refinement + Live Thinking & Speed Metrics**: Manual toggle for 5-category colloquial-to-professional prompt refinement; real-time thinking timer (`s`) and generation speed (`tok/s`) badges on every response.
- **Safe Declarative `/` Plugins & Bilingual UI**: JSON-schema-validated slash commands (zero arbitrary code execution), instant **English / 中文** UI toggle, and drag-and-drop session ordering/deletion.

---

## Project Structure

```text
tricore-ai/
├── server.py           # FastAPI app, SSE streaming, REST APIs, API key auto-detection
├── orchestrator.py     # Tri-core async orchestrator, stream delimiter filter, self-check, memory lock
├── weight_engine.py    # 4-scenario × 3-core EMA weight matrix & hysteresis sleep/wake engine
├── storage.py          # SQLite3 WAL persistence (5 tables) & single-main snowball billing comparison
├── llm_client.py       # Unified async OpenAI-compatible multi-provider client + reasoning max_tokens guard
├── index.html          # Zero-build bilingual dark web console (Tailwind CDN + ES6 JS + SSE)
├── test_smoke.py       # 10 end-to-end automated smoke tests (offline mock, zero API cost)
├── eval_benchmark.py   # 300-question 4-group benchmark + 20-turn long-memory stress test
├── requirements.txt    # Python dependencies
├── Dockerfile          # Lightweight python:3.11-slim container build
└── .env.example        # Environment variable template
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd tricore-ai
pip install -r requirements.txt
```

### 2. Start the Server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Open <http://127.0.0.1:8000> in your browser, click **API Keys**, paste your key(s) into the 3-row panel (provider & models are auto-detected), and start chatting immediately—no manual `.env` editing required.

*(Optional: you can also copy `.env.example` to `.env` and configure keys via environment variables.)*

### 3. Run Tests & Benchmark (No API Key Needed)

```bash
# Run all 10 end-to-end smoke tests
pytest -v -s test_smoke.py

# Run 300-question 4-group cost/latency comparison + 20-turn long-memory test
python eval_benchmark.py --mode mock
```

---

## Docker Deployment

```bash
docker build -t tricore-ai:latest .
docker run -d --name tricore-ai \
  -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  tricore-ai:latest
```
