# Tri-Core AI —— 异构多智能体协同助学系统

面向自主学习的低成本多核异构智能体协同与分层记忆助学系统（Tri-Core AI），采用 FastAPI + SQLite3 WAL + 单文件极简白色 Web 控制台，支持容器化部署与高校智汇平台入驻。

## 核心架构特性

- **三核异构路由（Eco / Deep 双模式）**：
  - **Eco 模式**：简单任务走副核 A 快车道（主核 0 消耗）；复杂任务由主核输出高密度骨架、副核 A 流式扩写；检测到用户负反馈时自动降级主核保底并扣减副核 A 权重。
  - **Deep 模式**：并发唤醒未休眠副核会诊（独立超时隔离），由主核综合裁决并流式输出，通过滑动尾窗过滤器彻底隐藏 `===EVAL_JSON===` 评测块，实时驱动三维 EMA 权重演化。
- **动态路由权重与滞回休眠引擎**（`weight_engine.py`）：覆盖 `logic_code`、`fact_analysis`、`creative_copy`、`general` 四大场景，支持锚点回归 EMA、人工锁定与滞回休眠/唤醒。
- **冷热分层与意图门控记忆**（`storage.py` + `orchestrator.py`）：冷记忆零成本持久化每轮原档并支持按 `turn_id` 精准回溯；6 栏结构化热记忆支持 `自动 / 强制记录 / 跳过记录` 三态门控与异步原子更新。
- **透明账单与单主核滚雪球成本对比**：实时记录各角色 Token 消耗与费用，按传统单主核累计上下文模型估算基准成本并计算净省比例。
- **声明式安全扩展插件**：纯 JSON Schema 声明式 `/` 斜杠插件，内置 `/cpp-debug`、`/paper-polish`、`/math-step`，严禁执行任意用户代码。

## 快速开始

### 1. 安装依赖

```bash
cd tricore-ai
pip install -r requirements.txt
```

### 2. 配置 API Key

复制环境变量模板并填入至少一个模型厂商的 API Key：

```bash
cp .env.example .env
```

在 `.env` 中配置 `DEEPSEEK_API_KEY`、`QWEN_API_KEY`、`OPENAI_API_KEY`、`MOONSHOT_API_KEY` 或 `GEMINI_API_KEY`，以及默认三核映射：

```env
DEFAULT_MAIN_MODEL=deepseek:deepseek-reasoner
DEFAULT_SUB_A_MODEL=deepseek:deepseek-chat
DEFAULT_SUB_B_MODEL=qwen:qwen-turbo
```

### 3. 本地启动

```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

启动后在浏览器访问：<http://localhost:8000>

### 4. 运行自动化冒烟测试（无需真实 API Key）

```bash
pytest -v -s test_smoke.py
# 或直接运行：
python test_smoke.py
```

## Docker 容器化部署

```bash
docker build -t tricore-ai:latest .
docker run -d --name tricore-ai \
  -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  tricore-ai:latest
```
