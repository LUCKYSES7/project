# Tri-Code（Tri-Core AI）

[English](README.md) | **简体中文**

**Tri-Code** 是一个轻量、成本透明的**多核异构多智能体路由编排与分层记忆系统**（自带零构建暗色 Web 控制台）。

### 一句话看懂它是干什么的
传统对话把**所有问题 + 越滚越长的历史上下文**一股脑全发给最贵的旗舰模型，既慢又烧钱。  
**Tri-Code** 用 **1 个强主核（Main）+ 2 个轻量副核（Sub-A / Sub-B）** 协同工作：简单任务走低价快车道（主核 0 消耗），复杂任务由主核出骨架、副核扩写，高难任务多核并发会诊，配合冷热分层记忆，在保证回答质量的同时大幅降低 Token 成本。

---

## 一张表看懂核心路由机制

| 模式 / 路由 | 触发条件 | 执行流程 | 价值 |
| --- | --- | --- | --- |
| **Eco · 快车道** (`fast_path_sub_a`) | 常规/简单任务 | 副核 A 直接流式作答，**主核 0 消耗** | 相对全用主核最高可省 80%+ 费用 |
| **Eco · 骨架扩写** (`skeleton_fill`) | 复杂任务（受省钱倾向滑块控制） | 主核输出高密度核心骨架，副核 A 流式扩写 | 用极少的主核输出 Token 拿到旗舰级逻辑 |
| **Eco · 自检自动升级** (`auto_upgrade_main`) | 副核回答含不确定表述或代码块未闭合 | 自动拦截并无缝升级主核重答，同时微调扣减副核权重 | 事前防翻车，不用等用户手动纠错 |
| **Eco · 负反馈保底** (`main_fallback`) | 用户对回答提出异议 | 主核直接接管重答并扣减副核 A 权重 | 自动兜底 + 持续演化路由偏好 |
| **Deep · 并发会诊** (`deep_parallel`) | 高难推理 / 复杂排障 | 并行唤醒未休眠副核会诊，主核综合裁决并通过隐藏评测块更新 EMA 权重 | 多视角纠偏，低效副核自动休眠省钱 |

---

## 核心功能亮点

- **网页直填三核 API 密钥 + 自动识别大模型**：无需在命令行改配置文件；在弹窗三行分别填入主核 / 副核 A / 副核 B 的 API Key（支持 DeepSeek / OpenAI 及中转 / 通义千问 / Kimi / Gemini），自动探测所属厂商并填入推荐模型。
- **路由省钱倾向 + 会话预算上限**：支持 `极省 / 均衡 / 稳妥` 三档切换；可设置单会话人民币预算上限，80% 黄色预警、100% 自动强制锁定 Eco 模式防止超支。
- **动态路由权重 + 滞回休眠引擎**：按 4 大场景（`logic_code`、`fact_analysis`、`creative_copy`、`general`）动态维护三核权重；副核权重 `< 30` 自动休眠跳过调用，`>= 40` / 切换场景 / 冷却结束自动唤醒，支持手动锁定。
- **冷热分层记忆 + 6 栏只读锁**：
  - **冷记忆**零成本落盘每轮原话，支持按轮次号精准回溯原文；
  - **热记忆**维护 6 栏精炼 JSON（`meta` / `profile` / `decisions` / `exact_entities` / `open_loops` / `timeline_index`），支持 `自动 / 强制记录 / 跳过记录` 三态门控与单栏 🔒 只读锁，防止后台更新误改关键实体。
- **可选口语提纯 + 思考时间与效率显示**：默认关闭、支持手动开启 5 类口语提纯；每条回答实时显示思考耗时（`s`）与生成速率（`tok/s`）。
- **中英文实时切换 + 拖拽排序 + 安全声明式插件**：右上角一键切换 `中文 / EN`；左侧会话支持任意拖拽排序与删除；`/` 插件仅允许纯声明式 JSON，严禁任意代码执行。

---

## 目录结构

```text
tricore-ai/
├── server.py           # FastAPI 服务、SSE 流式对话、REST 接口与 API 密钥自动识别
├── orchestrator.py     # 三核异步编排器、防泄露尾窗过滤器、低置信度自检、热记忆只读锁
├── weight_engine.py    # 4 场景 × 3 核心动态路由权重与滞回休眠唤醒引擎
├── storage.py          # SQLite3 WAL 持久化（5 张表）与单主核滚雪球成本对比算法
├── llm_client.py       # 多厂商统一异步客户端（含推理模型 max_tokens 自动扩容）
├── index.html          # 单文件零构建暗色双语 Web 控制台
├── test_smoke.py       # 10 项端到端自动化冒烟测试（离线 Mock，零费用）
├── eval_benchmark.py   # 300 题 4 组对比评测 + 20 轮“埋雷题”长记忆压测
├── requirements.txt    # Python 依赖清单
├── Dockerfile          # 轻量 Python 3.11-slim 容器部署文件
└── .env.example        # 环境变量模板
```

---

## 三步快速启动

### 1. 安装依赖

```bash
cd tricore-ai
pip install -r requirements.txt
```

### 2. 启动服务

```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

浏览器打开 <http://127.0.0.1:8000>，点击 **「配置 API 密钥」** 粘贴密钥（自动识别厂商和模型），保存后即可直接对话。

### 3. 运行自动化测试与评测（无需真实 API Key）

```bash
# 运行全部 10 项端到端冒烟测试
pytest -v -s test_smoke.py

# 运行 300 题 4 组横向对比 + 20 轮长记忆压测
python eval_benchmark.py --mode mock
```

---

## Docker 容器化部署

```bash
docker build -t tricore-ai:latest .
docker run -d --name tricore-ai \
  -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  tricore-ai:latest
```
