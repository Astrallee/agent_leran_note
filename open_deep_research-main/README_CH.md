# 🔬 Open Deep Research

<img width="1388" height="298" alt="完整架构图" src="https://github.com/user-attachments/assets/12a2371b-8be2-4219-9b48-90503eb43c69" />

深度研究已成为 Agent 应用中广受关注的方向之一。Open Deep Research 是一个简单、可配置的开源深度研究 Agent，支持多种模型提供商、搜索工具和 MCP 服务器。其性能可与许多流行的深度研究 Agent 相媲美（参见 [Deep Research Bench 排行榜](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)）。

<img width="817" height="666" alt="应用截图（2025-07-13）" src="https://github.com/user-attachments/assets/052f2ed3-c664-4a4f-8ec2-074349dcaa3f" />

### 🔥 最近更新

**2025 年 8 月 14 日**：免费课程已上线，介绍如何构建开源深度研究系统：[课程](https://academy.langchain.com/courses/deep-research-with-langgraph)，以及[课程代码仓库](https://github.com/langchain-ai/deep_research_from_scratch)。

**2025 年 8 月 7 日**：新增 GPT-5，并更新了 Deep Research Bench 中 GPT-5 的评估结果。

**2025 年 8 月 2 日**：在 [Deep Research Bench 排行榜](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)上达到第 6 名，总分为 0.4344。

**2025 年 7 月 30 日**：阅读[博客文章](https://rlancemartin.github.io/2025/07/30/bitter_lesson/)，了解项目从早期实现演进到当前版本的过程。

**2025 年 7 月 16 日**：阅读[项目博客](https://blog.langchain.com/open-deep-research/)，或观看[介绍视频](https://www.youtube.com/watch?v=agGiWUpxkhg)快速了解项目。

### 🚀 快速开始

1. 克隆仓库并创建、激活虚拟环境：

```bash
git clone https://github.com/langchain-ai/open_deep_research.git
cd open_deep_research
uv venv
source .venv/bin/activate  # Windows：.venv\Scripts\activate
```

2. 安装依赖：

```bash
uv sync
# 或
uv pip install -r pyproject.toml
```

3. 创建 `.env` 文件，以配置模型、搜索工具等环境变量：

```bash
cp .env.example .env
```

4. 在本地启动 Agent 的 LangGraph 服务：

```bash
# 安装依赖并启动 LangGraph 服务
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

启动后，浏览器会打开 LangGraph Studio UI。

```text
- 🚀 API：http://127.0.0.1:2024
- 🎨 Studio UI：https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API 文档：http://127.0.0.1:2024/docs
```

在 `messages` 输入框中输入问题并点击 `Submit`。可以在 `Manage Assistants` 标签页中选择不同的配置。

### ⚙️ 配置

#### LLM（大语言模型）🧠

Open Deep Research 通过 [`init_chat_model()` API](https://python.langchain.com/docs/how_to/chat_models_universal_init/) 支持多种 LLM 提供商。系统会使用模型执行多种任务。更多信息请查看 [`configuration.py`](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py) 中对应的模型配置字段；这些配置也可以在 LangGraph Studio UI 中修改。

- **摘要模型**（默认：`openai:gpt-4.1-mini`）：总结搜索 API 返回的结果。
- **研究模型**（默认：`openai:gpt-4.1`）：驱动搜索研究 Agent。
- **压缩模型**（默认：`openai:gpt-4.1`）：压缩研究结果。
- **最终报告模型**（默认：`openai:gpt-4.1`）：撰写最终报告。

> 注意：所选模型需要支持[结构化输出](https://python.langchain.com/docs/integrations/chat/)和[工具调用](https://python.langchain.com/docs/how_to/tool_calling/)。

> 注意：使用 OpenRouter 时，请参考[此指南](https://github.com/langchain-ai/open_deep_research/issues/75#issuecomment-2811472408)；使用 Ollama 运行本地模型时，请参考[设置说明](https://github.com/langchain-ai/open_deep_research/issues/65#issuecomment-2743586318)。

#### 搜索 API 🔍

Open Deep Research 支持多种搜索工具，默认使用 [Tavily](https://www.tavily.com/) 搜索 API。项目兼容 MCP，也支持 Anthropic 和 OpenAI 的原生网页搜索。详情请查看 [`configuration.py`](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py) 中的 `search_api` 和 `mcp_config` 字段；这些配置可以在 LangGraph Studio UI 中修改。

#### 其他配置

更多可自定义 Open Deep Research 行为的设置，请查看 [`configuration.py`](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py) 中的配置字段。

### 📊 评估

Open Deep Research 配置为使用 [Deep Research Bench](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard) 进行评估。该基准包含 100 个博士级研究任务（50 个英文任务、50 个中文任务），由领域专家围绕 22 个领域（例如科学与技术、商业与金融）设计，用于模拟真实的深度研究需求。基准包含两项评估指标，排行榜采用 RACE 分数。该指标使用 Gemini 作为 LLM 评审，将研究报告与专家编写的黄金标准报告集进行比较并评分。

#### 使用方法

> 警告：根据所选模型不同，运行全部 100 个样例可能产生约 20 至 100 美元的费用。

数据集可通过[此 LangSmith 链接](https://smith.langchain.com/public/c5e7a6ad-fdba-478c-88e6-3a388459ce8b/d)访问。运行以下命令开始评估：

```bash
# 在 LangSmith 数据集上运行完整评估
python tests/run_evaluate.py
```

运行后会生成一个 LangSmith 实验链接，实验名称为 `YOUR_EXPERIMENT_NAME`。完成评估后，可将结果提取为 JSONL 文件，以便提交至 Deep Research Bench：

```bash
python tests/extract_langsmith_data.py --project-name "YOUR_EXPERIMENT_NAME" --model-name "you-model-name" --dataset-name "deep_research_bench"
```

命令会生成符合要求的文件 `tests/expt_results/deep_research_bench_model-name.jsonl`。将该 JSONL 文件移至本地的 Deep Research Bench 仓库，并按照其[快速开始指南](https://github.com/Ayanami0730/deep_research_bench?tab=readme-ov-file#quick-start)提交评估结果。

#### 评估结果

| 名称 | Commit | 摘要模型 | 研究模型 | 压缩模型 | 总费用 | Token 总数 | RACE 分数 | 实验 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| GPT-5 | [ca3951d](https://github.com/langchain-ai/open_deep_research/pull/168/commits) | openai:gpt-4.1-mini | openai:gpt-5 | openai:gpt-4.1 | — | 204,640,896 | 0.4943 | [LangSmith 实验](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-613c-4bda-8bde-f64f0422bbf3/compare?selectedSessions=4d5941c8-69ce-4f3d-8b3e-e3c99dfbd4cc&baseline=undefined) |
| 默认配置 | [6532a41](https://github.com/langchain-ai/open_deep_research/commit/6532a4176a93cc9bb2102b3d825dcefa560c85d9) | openai:gpt-4.1-mini | openai:gpt-4.1 | openai:gpt-4.1 | $45.98 | 58,015,332 | 0.4309 | [LangSmith 实验](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-613c-4bda-8bde-f64f0422bbf3/compare?selectedSessions=cf4355d7-6347-47e2-a774-484f290e79bc&baseline=undefined) |
| Claude Sonnet 4 | [f877ea9](https://github.com/langchain-ai/open_deep_research/pull/163/commits/f877ea93641680879c420ea991e998b47aab9bcc) | openai:gpt-4.1-mini | anthropic:claude-sonnet-4-20250514 | openai:gpt-4.1 | $187.09 | 138,917,050 | 0.4401 | [LangSmith 实验](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-613c-4bda-8bde-f64f0422bbf3/compare?selectedSessions=04f6002d-6080-4759-bcf5-9a52e57449ea&baseline=undefined) |
| Deep Research Bench 提交结果 | [c0a160b](https://github.com/langchain-ai/open_deep_research/commit/c0a160b57a9b5ecd4b8217c3811a14d8eff97f72) | openai:gpt-4.1-nano | openai:gpt-4.1 | openai:gpt-4.1 | $87.83 | 207,005,549 | 0.4344 | [LangSmith 实验](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-613c-4bda-8bde-f64f0422bbf3/compare?selectedSessions=e6647f74-ad2f-4cb9-887e-acb38b5f73c0&baseline=undefined) |

### 🚀 部署与使用

#### LangGraph Studio

按照[快速开始](#-快速开始)中的步骤在本地启动 LangGraph 服务，并通过 LangGraph Studio 测试 Agent。

#### 托管部署

可以轻松部署到 [LangGraph Platform](https://langchain-ai.github.io/langgraph/concepts/#deployment-options)。

#### Open Agent Platform

Open Agent Platform（OAP）是一个 UI，非技术用户可以通过它构建和配置自己的 Agent。用户可以为 Deep Researcher 配置适合特定问题的 MCP 工具和搜索 API。

我们已在 OAP 的公开演示实例中部署 Open Deep Research。添加 API Key 后即可体验 Deep Researcher：[前往体验](https://oap.langchain.com)。

你也可以部署自己的 OAP 实例，并向用户提供自定义 Agent（例如 Deep Researcher）：

1. [部署 Open Agent Platform](https://docs.oap.langchain.com/quickstart)
2. [将 Deep Researcher 添加到 OAP](https://docs.oap.langchain.com/setup/agents)

### 旧版实现 🏛️

`src/legacy/` 目录包含两个较早的实现，展示了自动化研究的其他实现方式。它们的性能不如当前实现，但可以帮助理解深度研究系统的不同设计思路。

#### 1. 工作流实现（`legacy/graph.py`）

- **计划与执行（Plan-and-Execute）**：结构化工作流，支持人在环路中参与规划。
- **顺序处理**：逐个生成报告章节，并进行反思。
- **交互控制**：允许用户反馈并批准报告计划。
- **注重质量**：通过迭代优化提高准确性。

#### 2. 多 Agent 实现（`legacy/multi_agent.py`）

- **Supervisor-Researcher 架构**：协调多个 Agent 协同工作。
- **并行处理**：多个研究员同时开展研究。
- **速度优先**：通过并发提高报告生成速度。
- **MCP 支持**：广泛集成模型上下文协议（MCP）。

---

本文件为原始 `README.md` 的中文翻译。项目版权归 LangChain，采用 MIT License；许可条款请参阅 [`LICENSE`](./LICENSE)。
