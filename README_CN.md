# Tri-Core AI

[English](README.md) | [简体中文](README_CN.md)

**面向降本增效的轻量级异构多智能体协同编排底座**。内置 `Eco / Deep` 双模式路由、带滞回休眠的 EMA 动态权重引擎，以及意图门控的冷热分层记忆。

在不依赖重型向量数据库和复杂 Agent 框架的前提下，通过 **FastAPI + 单文件 SQLite (WAL) + 极简 Web 前端**，目标在保持旗舰模型推理质量的同时，将高频日常任务的 **Output Token 成本压低 60%–75%**。

---

## 核心特性

- **“1 强 + 2 弱” Eco 省钱漏斗（直砍最贵的 Output Token）**
  - **快车道直出**：简单任务直接由高性价比副核（`sub_a`）作答，**主核 0 消耗**。
  - **骨架填肉**：复杂任务仅让旗舰主核吐出 `≤400` 字的核心推理骨架，再由 `sub_a` 流式扩写。
  - **Deep 并行会诊**：一键切换多核并发会诊，内置超时隔离与主核综合裁决。
- **防“自恋偏见”动态权重引擎 + 30/40 滞回休眠**
  - 面向代码、事实、写作、通用 4 类场景，采用三维增量评分评估副核贡献：
    `S = 0.4 × 盲区补充 + 0.4 × 准确度 + 0.2 × 采纳比例`
  - 使用带均值回归锚点的 EMA 公式平滑更新权重：
    `W(t+1) = (1 - α - γ)W(t) + αS(t) + γW_base`
  - **滞回休眠状态机**：副核权重跌破 `30` 自动休眠（直接跳过 API 调用省费），回升至 `≥40` 或切换场景后唤醒。
- **意图门控“后台异步史官” + SQLite 冷热分层记忆**
  - **热记忆**：复用极速副核（`sub_b`）在回复结束后异步维护 6 栏结构化 JSON（`meta`、`profile`、`decisions`、`exact_entities`、`open_loops`、`timeline_index`），防止长对话摘要丢细节。
  - **零成本门控**：前置路由顺手过滤寒暄闲聊（`record_memory: false`），**0 Token 消耗、0 记忆污染**。
  - **冷记忆精准回溯**：每轮原始问答零成本落盘 SQLite WAL，需要查旧账时按 `turn_id` 精准调回。
- **工程安全与实时成本可视化**
  - **滑动尾窗防泄露（DelimiterStreamFilter）**：SSE 流式推流时严丝合缝截断跨分片的 `===EVAL_JSON===` 打分标签。
  - **实时对比账单**：后台模拟“全用主核滚雪球累计上下文”基准开销，直观展示净省金额与百分比。
  - **声明式 JSON 插件**：支持 `/` 调用纯 JSON 模板插件，严禁服务端执行任意代码。

---

## 整体架构

```text
极简 Web 控制台 (SSE 推流 · Eco/Deep 切换 · 三态记忆门控 · 实时对比账单)
   │
   ▼
前置路由与意图门控 (sub_b) ──► Eco 省钱漏斗 (快车道 / 骨架+扩写)
   │                               └─► Deep 并行会诊 (多核并发 + 主核裁决)
   ├──► 后台异步史官 (门控触发)            │
   │         │                             ▼
   │         ▼                    DelimiterStreamFilter (拦截 ===EVAL_JSON===)
   │    SQLite WAL                         │
   │  (热 JSON / 冷原档)                   ▼
   └─────────────────────────► WeightEngine (EMA 动态权重 + 30/40 滞回休眠)
```

> 设计思路参考了 [FrugalGPT](https://github.com/stanford-futuredata/FrugalGPT)、[RouteLLM](https://github.com/lm-sys/RouteLLM)、MoA 与 [Letta (MemGPT)](https://github.com/letta-ai/letta)，针对单机与轻量部署做了工程化整合。

---

## 快速启动

### 1. 安装依赖
```bash
git clone [https://github.com/](https://github.com/)<你的用户名>/<你的仓库名>.git
cd <你的仓库名>
pip install -r requirements.txt
```

### 2. 配置密钥
将 `.env.example` 复制为 `.env` 并填入你的 API Key（兼容 OpenAI、DeepSeek、通义千问及任意 OpenAI 格式接口）。**切勿将 `.env` 提交到公开仓库。**

### 3. 启动服务
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
浏览器访问 `http://127.0.0.1:8000` 即可使用（同一局域网下同学可访问 `http://你的IP:8000`）。

### 4. 运行测试与对比评测
```bash
# 离线冒烟测试（不花钱）
pytest -v -s test_smoke.py

# 对比评测脚本（--mode live 为真实 API 评测）
python eval_benchmark.py --mode mock
```

---

## Docker 部署
```bash
docker build -t tricore-ai .
docker run -d -p 80:8000 --env-file .env tricore-ai
```

## License
MIT
