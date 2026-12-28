# Agent 工程学习与实践

本项目记录从学习 Agent 工程到独立实现一个资料研究助手的过程。

## 学习目标

以 Open Deep Research 作为开源案例，学习 Agent 的架构设计、工作流编排、状态管理、工具调用、并发研究和报告生成；随后将这些知识应用到课后实践项目 DataSearchAssistant。

## 项目结构

- `open_deep_research-main/`：Open Deep Research 开源源码及围绕它整理的学习资料。源码用于研究真实项目的架构和实现；学习路线、项目侦察和学习笔记用于记录阅读过程与核心结论。
- `DataSearchAssistant/`：课后实践项目，用于规划并逐步实现自己的资料研究助手。
- `DataSearchAssistant/pic/`：资料研究助手学习文档中的配图资源。

## Open Deep Research 学习状态

已完成对 `open_deep_research-main/` 的整体学习，覆盖项目侦察、核心执行链、状态与并发、工程支撑模块、历史方案对比和项目复盘。

### 已掌握的主要内容

- 使用 LangGraph 组织 Main Graph、Supervisor 子图和 Researcher 子图。
- 理解澄清、研究简报、任务分派、并行研究、结果压缩和最终报告生成的完整数据流。
- 理解 `State`、`MessagesState`、`Reducer` 与主图、子图之间的状态传递。
- 理解 Supervisor 如何规划研究、并发启动 Researcher，以及如何汇总研究笔记。
- 理解搜索工具、MCP、模型配置、迭代上限、异常重试和最终报告容错。
- 理解 LangGraph Server 的启动入口、认证与资源访问控制。
- 理解 Deep Research Bench 等评估脚本及报告质量评估方式。
- 能区分当前主实现与 `src/legacy/` 中的工作流、旧版多 Agent 实现。

### 学习文档导航

- [学习路线](open_deep_research-main/学习路线.md)：学习阶段、任务清单与复盘方法。
- [项目侦察](open_deep_research-main/项目结构.md)：目录结构、模块职责、入口和一次请求的执行链。
- [学习笔记](open_deep_research-main/学习笔记.md)：LangGraph、状态流、核心节点与关键实现记录。
- [中文项目说明](open_deep_research-main/README_CH.md)：Open Deep Research 的配置、评估与部署说明。
- [实践项目路线](DataSearchAssistant/学习路线.md)：资料研究助手的学习和实现阶段。

## 学习与实践路径

1. **认识开源项目**：梳理目录、入口、模块职责和完整请求执行链。
2. **深入核心实现**：沿着工作流研究状态、Supervisor、Researcher、工具调用和报告生成。
3. **理解工程支撑**：研究配置、搜索与 MCP、异常处理、评估和部署。
4. **独立完成实践项目**：在 DataSearchAssistant 中自行设计并实现资料研究助手，逐步完善搜索、筛选、总结和引用能力。
5. **复盘与验证**：不看源码复述整体架构和执行过程，并说明关键设计取舍。

## 最终目标

不仅能看懂一个 Agent 项目，还能把需求转化为模块设计和执行流程，并独立实现一个具备资料搜索、分析与引用输出能力的研究助手。

下一阶段从“理解项目”进入“独立实现”：在 `DataSearchAssistant/` 中设计最小可用版本，再逐步补充并发搜索、上下文管理、状态持久化、异常重试、引用校验和质量评估。



## 引用
下述项目文档 仅供学习资料参考学习，没有更改功能代码，但做了删减。版权署名等归原作者所有。
整体Agent学习框架路线参考(https://github.com/datawhalechina/Agent-Learning-Hub)

在Agent涉及到RAG部分学习框架参考（https://datawhalechina.github.io/all-in-rag/#/chapter1/01_RAG_intro）

DataSearchAssistant：（https://github.com/langchain-ai/open_deep_research）

gpt-researcher ：（https://github.com/assafelovic/gpt-researcher）