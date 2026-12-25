"""Main LangGraph implementation for the Deep Research agent."""

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from open_deep_research.configuration import (
    Configuration,
)
from open_deep_research.prompts import (
    clarify_with_user_instructions,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    final_report_generation_prompt,
    lead_researcher_prompt,
    research_system_prompt,
    transform_messages_into_research_topic_prompt,
)
from open_deep_research.state import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ConductResearch,
    ResearchComplete,
    ResearcherOutputState,
    ResearcherState,
    ResearchQuestion,
    SupervisorState,
)
from open_deep_research.utils import (
    anthropic_websearch_called,
    get_all_tools,
    get_api_key_for_model,
    get_model_token_limit,
    get_notes_from_tool_calls,
    get_today_str,
    is_token_limit_exceeded,
    openai_websearch_called,
    remove_up_to_last_ai_message,
    think_tool,
)

# Initialize a configurable model that we will use throughout the agent
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

"""
AgentState：主图状态继承了 MessagesState   ：
    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: Optional[str]
    raw_notes: Annotated[list[str], override_reducer] = []
    notes: Annotated[list[str], override_reducer] = []
    final_report: str
主图的 messages 继承自 MessagesState，使用 LangGraph 的消息归并规则。


在  clarify_with_user  这个节点：  
增加了： 
    -  messages  // 主对话字段记录用户和主 Agent 之间的消息
    

supervisor_messages、notes、raw_notes 使用 override_reducer：
普通列表更新会追加；
收到 {"type": "override", "value": ...} 则整体替换。
"""
async def clarify_with_user(state: AgentState, config: RunnableConfig) -> Command[Literal["write_research_brief", "__end__"]]:
    """
    分析用户的信息，如果search范围不清晰的话，向用户提出澄清问题。
    这个函数在research运行之前确定用户的请求是否需要澄清。如果不用就直接进行research。
    
    Args:
        state: Current agent state containing user messages.（当前agent的state，包含用户的消息）
        config: Runtime configuration with model settings and preferences.（运行时配置，包含模型设置和偏好）

    Returns:
        Command， 一个简洁的问题或者处理research摘要
        
    """
    # Step 1: Check if clarification is enabled in configuration
    # 从运行配置中读取项目设置
    configurable = Configuration.from_runnable_config(config)
    # 如果关闭了“向用户澄清”的功能，
    # 就跳过澄清，直接进入研究简报节点
    if not configurable.allow_clarification:
        # Skip clarification step and proceed directly to research
        return Command(goto="write_research_brief")
    
    # Step 2: Prepare the model for structured clarification analysis
    # 取出当前对话消息
    messages = state["messages"]
    model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # Configure model with structured output and retry logic
    clarification_model = (
    configurable_model
    .with_structured_output(ClarifyWithUser) # 要求模型结果符合 ClarifyWithUser 这个数据结构
    .with_retry(stop_after_attempt=configurable.max_structured_output_retries)#调用出错时，最多按设定次数重试。注意它不是“保证成功”，重试耗尽仍可能报错。
    .with_config(model_config)#给这个模型调用附上本次运行的参数，例如模型名称、token 上限、API Key 和追踪标签。
)
    
    # Step 3: Analyze whether clarification is needed
    # 把对话消息和当前日期放进澄清提示词
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages), 
        date=get_today_str()
    )
    
    # ainvoke() 是 LangChain 提供的方法，它表示“异步地调用这个模型”。调用后会得到一个等待结果的对象，所以前面需要 await
    response = await clarification_model.ainvoke([HumanMessage(content=prompt_content)])
    
    # Step 4: Route based on clarification analysis
    if response.need_clarification:
        # End with clarifying question for user
        return Command(
            goto=END, 
            update={"messages": [AIMessage(content=response.question)]}
        )
    else:
        # Proceed to research with verification message
        return Command(
            goto="write_research_brief", 
            update={"messages": [AIMessage(content=response.verification)]}
        )

"""
在write_research_brief这个节点  AgentState：主图状态:
更新了：
    - research_brief 这个参数，把用户请求整理成的整体研究目标。
    -  supervisor_messages 参数，记录Supervisor 的内部消息历史，后续 Supervisor 循环追加

作为Supervisor 子图输入传入同名字段  

"""
async def write_research_brief(state: AgentState, config: RunnableConfig) -> Command[Literal["research_supervisor"]]:
    """
    转化用户messages为结构化的research摘要，初始化supervisor。
    Transform user messages into a structured research brief and initialize supervisor.
    这个函数分析用户的消息，生成一个集中的research摘要，指导research supervisor。同时发起初始化supervisor 上下文内容，附上适当的提示词和指令。
    This function analyzes the user's messages and generates a focused research brief that will guide the research supervisor. It also sets up the initial supervisor context with appropriate prompts and instructions.
    
    Args:
        state: Current agent state containing user messages
        config: Runtime configuration with model settings
        
    Returns:
        Command to proceed to research supervisor with initialized context
    """
    # Step 1: Set up the research model for structured output
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # Configure model for structured research question generation
    research_model = (
        configurable_model
        .with_structured_output(ResearchQuestion)
    .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )
    
    # Step 2: Generate structured research brief from user messages
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])),
        date=get_today_str()
    )
    response = await research_model.ainvoke([HumanMessage(content=prompt_content)])
    
    # Step 3: Initialize supervisor with research brief and instructions
    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations
    )
    
    return Command(
        goto="research_supervisor", 
        # 写入的是主图状态的  research_brief 和 supervisor_messages 字段
        update={
            "research_brief": response.research_brief,
            "supervisor_messages": {
                "type": "override",
                "value": [
                    SystemMessage(content=supervisor_system_prompt),
                    HumanMessage(content=response.research_brief)
                ]
            }
        }
    )

"""
在 supervisor 这个节点  

SupervisorState：子图状态
    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str
    notes: Annotated[list[str], override_reducer] = []
    research_iterations: int = 0
    raw_notes: Annotated[list[str], override_reducer] = []

更新了：
    -  supervisor_messages 参数，记录Supervisor 的内部消息历史，子图循环中持续追加
    -  research_brief:  从主图传入
    - research_iterations  ： Supervisor 已调用模型的轮数  从 0 开始，每次运行 supervisor 节点加一
"""
async def supervisor(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor_tools"]]:
    """Lead research supervisor that plans research strategy and delegates to researchers.
    引导research supervisor，规划研究策略并分配给researcher。  这里两个角色 supervisor 和 researchers。
    
    The supervisor analyzes the research brief and decides how to break down the research into manageable tasks. It can use think_tool for strategic planning, ConductResearch to delegate tasks to sub-researchers, or ResearchComplete when satisfied with findings.
    supervisor分析上述给到的research brief,并且决定怎么去拆分成可管理的任务。它可以使用think_tool来进行战略规划。ConductResearch分配任务给子-researcher,或者当满意研究结果时使用ResearchComplete。
    Args:
        state: Current supervisor state with messages and research context
        config: Runtime configuration with model settings
        
    Returns:
        Command to proceed to supervisor_tools for tool execution
    """
    # Step 1: Configure the supervisor model with available tools
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # Available tools: research delegation, completion signaling, and strategic thinking
    lead_researcher_tools = [ConductResearch, ResearchComplete, think_tool]
    
    # Configure model with tools, retry logic, and model settings
    research_model = (
        configurable_model
        .bind_tools(lead_researcher_tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )
    
    # Step 2: Generate supervisor response based on current context
    supervisor_messages = state.get("supervisor_messages", [])
    response = await research_model.ainvoke(supervisor_messages)
    
    # Step 3: Update state and proceed to tool execution
    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],# 旧轮次的模型回复仍在 supervisor_messages 历史里
            "research_iterations": state.get("research_iterations", 0) + 1  #每次调用模型后都会加一  记录 supervisor的迭代次数
        }
    )

"""
在supervisor这个子图节点 AgentState：主图状态:

更新了：
    - notes  :Supervisor 汇总的研究结果。Supervisor 子图结束时写入，最终报告节点读取
    
在 supervisor子图节点里把 Researcher 子图节点：
更新了：    
    - raw_notes  研究过程中收集的原始材料， Researcher 的结果逐步汇总回来
    
    
SupervisorState：子图状态
    - notes ：汇总给主图最终报告使用的研究结果。Supervisor 子图结束时生成

"""
async def supervisor_tools(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor", "__end__"]]:
    """Execute tools called by the supervisor, including research delegation and strategic thinking.
    执行supervisor选中的这个tool，包括research delegation和strategic thinking。
    This function handles three types of supervisor tool calls:
    这个函数有三类supervisor工具调用：
    1. think_tool - Strategic reflection that continues the conversation（战略反思，继续对话）
    2. ConductResearch - Delegates research tasks to sub-researchers（委托研究任务给子研究者）
    3. ResearchComplete - Signals completion of research phase（信号研究阶段完成）

    Args:
        state: Current supervisor state with messages and iteration count
        config: Runtime configuration with research limits and model settings
        
    Returns:
        Command to either continue supervision loop or end research phase
        
    注意：
    这个函数在选择tools list执行器的时候，  most_recent_message是 supervisor_messages 中最近的一条消息，通常是刚才 supervisor 节点收到的模型回复。它本身是一个 AIMessage，其中的 .tool_calls 是一张列表：
    most_recent_message
    └── tool_calls
        ├── 第 1 个工具调用
        ├── 第 2 个工具调用
        └── ...
        
    项目允许把独立的研究任务同时交给多个 Researcher，提示词也写了可以对不同子主题分别分派。因此，代码筛选出所有 ConductResearch 调用，再用 asyncio.gather() 并行执行，而不是只处理第一个。
    
    """
    # Step 1: Extract current state and check exit conditions
    # 读取状态和配置
    configurable = Configuration.from_runnable_config(config)
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]  #最近一次的tool_calls 
    
    # Define exit criteria for research phase
    # 判断是否结束  
    exceeded_allowed_iterations = research_iterations > configurable.max_researcher_iterations    #迭代次数是否大于最大限制次数
    no_tool_calls = not most_recent_message.tool_calls   # 是否没有工具调用
    # 只要最新这条模型回复的工具调用中有一个是 ResearchComplete，就认为研究阶段结束。
    research_complete_tool_call = any(
        tool_call["name"] == "ResearchComplete" 
        for tool_call in most_recent_message.tool_calls
    )   # 是否有研究完成的工具调用
    
    # Exit if any termination condition is met
    # 如果迭代次数超限、模型没有提出工具调用，或模型调用了 ResearchComplete，就提取已有笔记并以 goto=END 结束 Supervisor 子图
    if exceeded_allowed_iterations or no_tool_calls or research_complete_tool_call:
        return Command(
            goto=END,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", "")
            }
        )
    
    # Step 2: Process all tool calls together (both think_tool and ConductResearch)
    # 把 Supervisor 模型刚提出的工具调用转成实际动作，并把每个动作的结果放回对话状态，让 Supervisor 下一轮继续判断。
    
    # 1. 准备收集结果的列表
    all_tool_messages = []  # 收集所有动作的结果
    update_payload = {"supervisor_messages": []}  # ：准备写回图状态的更新内容。
    
    # Handle think_tool calls (strategic reflection)
    # 先筛选出模型调用的 think_tool： 需要反思
    """think_tool 也用列表筛选，这样即使某次回复里有多个反思调用，也都能逐个处理。不过提示词要求 think_tool 不要和其他工具并行调用
    
    提示词要求 Supervisor 先用 think_tool 规划，之后再分派研究任务；也明确要求不要把 think_tool 和其他工具并行调用。因此，预期流程更像这样： 
        Supervisor 第 1 轮：think_tool（规划）
        Supervisor 第 2 轮：ConductResearch(A)、ConductResearch(B)、ConductResearch(C)
    但是代码的情况是：
    如果同一条模型回复同时包含 think_tool 和 ConductResearch：
        模型已经一次性生成了两种调用，包括研究任务的参数。
        代码先把反思内容包装成 ToolMessage，记录下来。
        接着按已经生成的参数启动 ConductResearch。
        两种调用的结果都写回消息状态，等下一次调用 Supervisor 模型时，它才会同时看到这些结果。
    这一轮的反思不会改变这一轮已经生成的研究任务；它最多影响下一轮 Supervisor 的判断。
    """
    
    think_tool_calls = [
        tool_call for tool_call in most_recent_message.tool_calls 
        if tool_call["name"] == "think_tool"
    ]
    # 把模型提供的反思内容取出来，包装为 ToolMessage
    # 只是把反思内容记录下来，并按工具调用 ID 返回一条对应的“工具结果”消息。这样下一轮模型可以在对话历史里看到自己的反思。
    for tool_call in think_tool_calls:
        reflection_content = tool_call["args"]["reflection"]
        all_tool_messages.append(ToolMessage(
            content=f"Reflection recorded: {reflection_content}",
            name="think_tool",
            tool_call_id=tool_call["id"]
        ))
    
    # Handle ConductResearch calls (research delegation)
    # 处理 ConductResearch 调用： 需要分配研究任务给子研究者
    conduct_research_calls = [
        tool_call for tool_call in most_recent_message.tool_calls 
        if tool_call["name"] == "ConductResearch"
    ]
    
    if conduct_research_calls:
        try:
            # Limit concurrent research units to prevent resource exhaustion
            # 如果模型一次提出多个研究任务，代码只执行配置上限内的任务，其余任务会收到“超过并发上限、未执行”的错误消息。
            allowed_conduct_research_calls = conduct_research_calls[:configurable.max_concurrent_research_units]
            overflow_conduct_research_calls = conduct_research_calls[configurable.max_concurrent_research_units:]
            
            # Execute research tasks in parallel
            # 每个 ConductResearch 调用都会提供一个 research_topic 。代码将它交给 researcher_subgraph：
            # 对每个调用，取出 tool_call["args"]["research_topic"]，作为输入传给 researcher_subgraph.ainvoke(...)。
            research_tasks = [
                researcher_subgraph.ainvoke({
                    "researcher_messages": [
                        HumanMessage(content=tool_call["args"]["research_topic"])
                    ],
                    "research_topic": tool_call["args"]["research_topic"]
                }, config) 
                for tool_call in allowed_conduct_research_calls
            ]
            
            tool_results = await asyncio.gather(*research_tasks)
            
            # Create tool messages with research results
            for observation, tool_call in zip(tool_results, allowed_conduct_research_calls):
                all_tool_messages.append(ToolMessage(
                    content=observation.get("compressed_research", "Error synthesizing research report: Maximum retries exceeded"),
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"]
                ))
            
            # Handle overflow research calls with error messages
            for overflow_call in overflow_conduct_research_calls:
                all_tool_messages.append(ToolMessage(
                    content=f"Error: Did not run this research as you have already exceeded the maximum number of concurrent research units. Please try again with {configurable.max_concurrent_research_units} or fewer research units.",
                    name="ConductResearch",
                    tool_call_id=overflow_call["id"]
                ))
            
            # Aggregate raw notes from all research results
            raw_notes_concat = "\n".join([
                "\n".join(observation.get("raw_notes", [])) 
                for observation in tool_results
            ])
            
            if raw_notes_concat:
                update_payload["raw_notes"] = [raw_notes_concat]
                
        except Exception as e:
            # Handle research execution errors
            if is_token_limit_exceeded(e, configurable.research_model) or True:
                # Token limit exceeded or other error - end research phase
                return Command(
                    goto=END,
                    update={
                        "notes": get_notes_from_tool_calls(supervisor_messages),
                        "research_brief": state.get("research_brief", "")
                    }
                )
    
    # Step 3: Return command with all tool results
    # supervisor_messages 原本包含模型刚才的回复和工具调用；现在再加入对应的 ToolMessage
    update_payload["supervisor_messages"] = all_tool_messages
    return Command(
        goto="supervisor",
        update=update_payload
    ) 

# Supervisor Subgraph Construction
# Creates the supervisor workflow that manages research delegation and coordination
supervisor_builder = StateGraph(SupervisorState, config_schema=Configuration)

# Add supervisor nodes for research management
supervisor_builder.add_node("supervisor", supervisor)           # Main supervisor logic
supervisor_builder.add_node("supervisor_tools", supervisor_tools)  # Tool execution handler

# Define supervisor workflow edges
supervisor_builder.add_edge(START, "supervisor")  # Entry point to supervisor

# Compile supervisor subgraph for use in main workflow
supervisor_subgraph = supervisor_builder.compile()

"""
ResearcherState 子图状态：
researcher_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int = 0
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []
    
- 更新了：
researcher_messages  ：Researcher 自己的研究对话。子图启动时放入分配给它的研究主题，之后追加模型回复和工具结果
research_topic：它负责的具体子任务   Supervisor 调用子图时传入
tool_call_iterations： Researcher 调用模型的轮数 从 0 开始，每次运行 researcher 节点加一



"""

async def researcher(state: ResearcherState, config: RunnableConfig) -> Command[Literal["researcher_tools"]]:
    """Individual researcher that conducts focused research on specific topics.
    独立的researcher 专注特定topic的research。
    This researcher is given a specific research topic by the supervisor and uses available tools (search, think_tool, MCP tools) to gather comprehensive information.It can use think_tool for strategic planning between searches.
    researcher由supervisor分配一个特定的research topic，使用可用的工具（搜索、think_tool、MCP工具）收集全面的信息。它可以在搜索之间使用think_tool进行战略规划。
    Args:
        state: Current researcher state with messages and topic context
        config: Runtime configuration with model settings and tool availability
        
    Returns:
        Command to proceed to researcher_tools for tool execution
    """
    # Step 1: Load configuration and validate tool availability
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    
    # Get all available research tools (search, MCP, think_tool)
    tools = await get_all_tools(config)
    if len(tools) == 0:
        raise ValueError(
            "No tools found to conduct research: Please configure either your "
            "search API or add MCP tools to your configuration."
        )
    
    # Step 2: Configure the researcher model with tools
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # Prepare system prompt with MCP context if available
    """
    指导 LLM 返回下一步的 AIMessage。这条消息可能：
    包含搜索工具调用，让程序去搜索；
    包含 think_tool 调用，让程序记录反思；
    不再调用工具，表示当前研究员准备结束研究。
    """
    
    researcher_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "", 
        date=get_today_str()
    )
    
    # Configure model with tools, retry logic, and settings
    research_model = (
        configurable_model
        .bind_tools(tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )
    
    # Step 3: Generate researcher response with system context
    messages = [SystemMessage(content=researcher_prompt)] + researcher_messages
    response = await research_model.ainvoke(messages)
    
    # Step 4: Update state and proceed to tool execution
    return Command(
        goto="researcher_tools",
        update={
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1
        }
    )

# Tool Execution Helper Function
# 尝试执行 Researcher 选中的工具；如果执行失败，就把异常转成错误文本返回
async def execute_tool_safely(tool, args, config):
    """Safely execute a tool with error handling."""
    try:
        return await tool.ainvoke(args, config)
    except Exception as e:
        return f"Error executing tool: {str(e)}"

"""
SupervisorState：子图状态
    - raw_notes  :所有 Researcher 返回的原始笔记   每次研究任务完成后汇总
"""

async def researcher_tools(state: ResearcherState, config: RunnableConfig) -> Command[Literal["researcher", "compress_research"]]:
    """Execute tools called by the researcher, including search tools and strategic thinking.
    执行researcher选择的tool调用，包括search tools和战略思考
    This function handles various types of researcher tool calls:
    1. think_tool - Strategic reflection that continues the research conversation（战略反思）
    2. Search tools (tavily_search, web_search) - Information gathering （搜索工具）
    3. MCP tools - External tool integrations（mcp 工具）
    4. ResearchComplete - Signals completion of individual research task
    
    Args:
        state: Current researcher state with messages and iteration count
        config: Runtime configuration with research limits and tool settings
        
    Returns:
        Command to either continue research loop or proceed to compression
    """
    # Step 1: Extract current state and check early exit conditions
    # 读取当前 Researcher 的状态，含消息历史、研究主题、工具调用次数等。
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]
    
    # Early exit if no tool calls were made (including native web search)
    has_tool_calls = bool(most_recent_message.tool_calls)# 模型有没有提出常规工具调用，例如 Tavily、MCP 或 think_tool。
    has_native_search = (
        openai_websearch_called(most_recent_message) or 
        anthropic_websearch_called(most_recent_message)
    )  # 模型有没有调用 OpenAI 或 Anthropic 自带的网页搜索
    
    # 都没有 goto compress_research，表示研究员没有提出任何工具调用，也没有使用内置搜索，直接进入压缩阶段。0 
    if not has_tool_calls and not has_native_search:
        return Command(goto="compress_research")
    
    # Step 2: Handle other tool calls (search, MCP tools, etc.)
    # . 获取工具并按名称索引
    tools = await get_all_tools(config)
    tools_by_name = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search"): tool 
        for tool in tools
    }
    
    # Execute all tool calls in parallel
    tool_calls = most_recent_message.tool_calls
    tool_execution_tasks = [
        execute_tool_safely(tools_by_name[tool_call["name"]], tool_call["args"], config) 
        for tool_call in tool_calls
    ]
    observations = await asyncio.gather(*tool_execution_tasks)
    
    # Create tool messages from execution results
    # 每个结果都被包装成 ToolMessage，并通过 tool_call_id 与原始调用对应。这样模型下一轮能看到“自己调用了什么工具，以及工具返回了什么”。
    tool_outputs = [
        ToolMessage(
            content=observation,
            name=tool_call["name"],
            tool_call_id=tool_call["id"]
        ) 
        for observation, tool_call in zip(observations, tool_calls)
    ]
    
    # Step 3: Check late exit conditions (after processing tools)
    """检查两个结束条件：
工具调用轮数达到配置上限；
模型调用了 ResearchComplete，表示当前研究任务已完成。
"""
    exceeded_iterations = state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete" 
        for tool_call in most_recent_message.tool_calls
    )
    
    if exceeded_iterations or research_complete_called:
        # End research and proceed to compression
        return Command(
            goto="compress_research",
            update={"researcher_messages": tool_outputs}
        )
    
    # Continue research loop with tool results
    return Command(
        goto="researcher",
        update={"researcher_messages": tool_outputs}
    )
'''


Researcher 子图:
-更新了：
    compressed_research :整理后的研究结果 compress_research 生成
    raw_notes： 该 Researcher 的原始材料  compress_research 从研究消息中收集
'''


async def compress_research(state: ResearcherState, config: RunnableConfig):
    """Compress and synthesize research findings into a concise, structured summary.
    总结和压缩研究发现，生成简明、结构化的摘要。
    This function takes all the research findings, tool outputs, and AI messages from
    a researcher's work and distills them into a clean, comprehensive summary while
    preserving all important information and findings.
    
    这个函数将研究员的所有研究发现、工具输出和 AI 消息进行提炼，生成一个简洁、全面的摘要，同时保留所有重要信息和发现。
    Args:
        state: Current researcher state with accumulated research messages
        config: Runtime configuration with compression model settings
        
    Returns:
        Dictionary containing compressed research summary and raw notes
    """
    # Step 1: Configure the compression model   读取配置并准备压缩模型
    configurable = Configuration.from_runnable_config(config)
    synthesizer_model = configurable_model.with_config({
        "model": configurable.compression_model,
        "max_tokens": configurable.compression_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.compression_model, config),
        "tags": ["langsmith:nostream"]
    })
    
    # Step 2: Prepare messages for compression   取出研究对话，并追加“开始整理”的指令
    researcher_messages = state.get("researcher_messages", [])
    
    """
    compress_research_system_prompt 是 System Prompt：给模型设定整理任务的完整规则，包括保留发现、处理重复、引用格式和最终输出结构。
    compress_research_simple_human_message 是追加在研究消息末尾的一条 HumanMessage：提醒模型“现在开始整理上面的研究内容，不要做摘要，要尽可能保留原始信息”。
    """
    
    
    # Add instruction to switch from research mode to compression mode
    # compress_research_simple_human_message 整理单个研究员的材料，但不要删减或概括有用信息，尽量保留原始发现，只改善表达和格式。
    researcher_messages.append(HumanMessage(content=compress_research_simple_human_message))
    
    # Step 3: Attempt compression with retry logic for token limit issues
    synthesis_attempts = 0
    max_attempts = 3
    # 模型调用最多尝试三次。下面每次会生成压缩提示词，再调用模型。
    while synthesis_attempts < max_attempts:
        try:
            # Create system prompt focused on compression task
            #  压缩阶段的 System Prompt，告诉模型怎样整理单个 Researcher 收集到的材料。
            compression_prompt = compress_research_system_prompt.format(date=get_today_str())
            messages = [SystemMessage(content=compression_prompt)] + researcher_messages
            
            # Execute compression
            response = await synthesizer_model.ainvoke(messages)
            
            # Extract raw notes from all tool and AI messages  
            # 从消息历史中筛出 AI 消息和工具消息
            raw_notes_content = "\n".join([
                str(message.content) 
                for message in filter_messages(researcher_messages, include_types=["tool", "ai"])
            ])
            
            # Return successful compression result
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content]
            }
            
        except Exception as e:
            synthesis_attempts += 1
            
            # Handle token limit exceeded by removing older messages
            if is_token_limit_exceeded(e, configurable.research_model):
                # 如果判断为 token 超限，就删除一部分消息历史后重试，试图缩短输入。
                researcher_messages = remove_up_to_last_ai_message(researcher_messages)
                continue
            
            # For other errors, continue retrying
            continue
    
    # Step 4: Return error result if all attempts failed
    raw_notes_content = "\n".join([
        str(message.content) 
        for message in filter_messages(researcher_messages, include_types=["tool", "ai"])
    ])
    # 如果三次尝试都失败，就返回错误信息和原始笔记内容，提示“最大重试次数已超出”。
    return {
        "compressed_research": "Error synthesizing research report: Maximum retries exceeded",
        "raw_notes": [raw_notes_content]
    }

# Researcher Subgraph Construction
# Creates individual researcher workflow for conducting focused research on specific topics
researcher_builder = StateGraph(
    ResearcherState, 
    output=ResearcherOutputState, 
    config_schema=Configuration
)

# Add researcher nodes for research execution and compression
researcher_builder.add_node("researcher", researcher)                 # Main researcher logic
researcher_builder.add_node("researcher_tools", researcher_tools)     # Tool execution handler
researcher_builder.add_node("compress_research", compress_research)   # Research compression

# Define researcher workflow edges
researcher_builder.add_edge(START, "researcher")           # Entry point to researcher
researcher_builder.add_edge("compress_research", END)      # Exit point after compression

# Compile researcher subgraph for parallel execution by supervisor
researcher_subgraph = researcher_builder.compile()


"""
在 final_report_generation 这个节点  
更新了：
- final_report ： final_report_generation 生成

"""


async def final_report_generation(state: AgentState, config: RunnableConfig):
    """Generate the final comprehensive research report with retry logic for token limits.
    生成最终可理解的research报告，包含token限制的重试逻辑。
    This function takes all collected research findings and synthesizes them into a well-structured, comprehensive final report using the configured report generation model.
    这个函数将所有收集起来的research发现进行综合，使用配置的报告生成模型生成结构良好、全面的最终报告。
    Args:
        state: Agent state containing research findings and context
        config: Runtime configuration with model settings and API keys
        
    Returns:
        Dictionary containing the final report and cleared state
    """
    # Step 1: Extract research findings and prepare state cleanup
    # 1. 取出研究发现，并准备清空已消费的笔记
    notes = state.get("notes", [])
    cleared_state = {"notes": {"type": "override", "value": []}}
    findings = "\n".join(notes)
    
    # Step 2: Configure the final report generation model  配置最终报告模型
    configurable = Configuration.from_runnable_config(config)
    writer_model_config = {
        "model": configurable.final_report_model,
        "max_tokens": configurable.final_report_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.final_report_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # Step 3: Attempt report generation with token limit retry logic
    max_retries = 3
    current_retry = 0
    findings_token_limit = None
    # 循环尝试生成报告。因为初始值是 0，条件是 <= 3，所以最多会有首次调用 + 3 次重试，共 4 次模型调用。
    while current_retry <= max_retries:
        try:
            # Create comprehensive prompt with all research context
            final_report_prompt = final_report_generation_prompt.format(
                research_brief=state.get("research_brief", ""),#总体研究目标；
                messages=get_buffer_string(state.get("messages", [])),#用户与系统的对话上下文；
                findings=findings,#收集到的研究发现；
                date=get_today_str()#当前日期
            )
            
            # Generate the final report
            final_report = await configurable_model.with_config(writer_model_config).ainvoke([
                HumanMessage(content=final_report_prompt)
            ])
            
            # Return successful report generation
            return {
                "final_report": final_report.content,  # 报告正文，供主图作为最终结果返回；
                "messages": [final_report],# 把模型报告也加入对话消息
                **cleared_state
            }
            
        except Exception as e:
            # Handle token limit exceeded errors with progressive truncation
            # 区分 token 超限和其他错误
            if is_token_limit_exceeded(e, configurable.final_report_model):
                current_retry += 1
                
                if current_retry == 1:
                    # First retry: determine initial truncation limit
                    # 从项目维护的模型限制表中查找该模型的上下文长度。查不到时就直接返回错误报告和失败消息。
                    model_token_limit = get_model_token_limit(configurable.final_report_model)
                    if not model_token_limit:
                        return {
                            "final_report": f"Error generating final report: Token limit exceeded, however, we could not determine the model's maximum context length. Please update the model map in deep_researcher/utils.py with this information. {e}",
                            "messages": [AIMessage(content="Report generation failed due to token limits")],
                            **cleared_state
                        }
                    # Use 4x token limit as character approximation for truncation
                    # 查到了则按下面的规则估算初始字符上限
                    findings_token_limit = model_token_limit * 4
                else:
                    # Subsequent retries: reduce by 10% each time
                    findings_token_limit = int(findings_token_limit * 0.9)
                
                # Truncate findings and retry
                findings = findings[:findings_token_limit]
                continue
            else:
                # Non-token-limit error: return error immediately
                return {
                    "final_report": f"Error generating final report: {e}",
                    "messages": [AIMessage(content="Report generation failed due to an error")],
                    **cleared_state
                }
    
    # Step 4: Return failure result if all retries exhausted
    return {
        "final_report": "Error generating final report: Maximum retries exceeded",
        "messages": [AIMessage(content="Report generation failed after maximum retries")],
        **cleared_state
    }

# Main Deep Researcher Graph Construction
# Creates the complete deep research workflow from user input to final report

# 创建一张有状态的流程图
deep_researcher_builder = StateGraph(
    AgentState, 
    input=AgentInputState, 
    config_schema=Configuration
)

# State 保存共享数据，Node 执行工作，Edge 决定接下来运行哪个节点

# Add main workflow nodes for the complete research process
# 把函数或子图注册为节点
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)           # User clarification phase
deep_researcher_builder.add_node("write_research_brief", write_research_brief)     # Research planning phase
deep_researcher_builder.add_node("research_supervisor", supervisor_subgraph)       # Research execution phase
deep_researcher_builder.add_node("final_report_generation", final_report_generation)  # Report generation phase

# Define main workflow edges for sequential execution
# 声明固定的节点连接关系。
# START、END：图的开始和结束。
deep_researcher_builder.add_edge(START, "clarify_with_user")                       # Entry point
deep_researcher_builder.add_edge("research_supervisor", "final_report_generation") # Research to report
deep_researcher_builder.add_edge("final_report_generation", END)                   # Final exit point

# Compile the complete deep researcher workflow
# 把图构建成可执行对象。
deep_researcher = deep_researcher_builder.compile()