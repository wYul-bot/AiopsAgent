# Agent 从零到一开发全流程指南

> 基于 SuperBizAgent 项目（FastAPI + LangGraph + Milvus + 通义千问）
> 适合有 CRUD 后端经验、正在学习 Agent 开发的开发者

---

## 核心认知（先记住这三句话）

```
1. Agent = LLM（大脑） + Tools（手） + Loop（循环）
2. 你写的不是"怎么做"，而是"有什么能力"和"边界在哪"
3. API层/Service层/配置/部署 和 CRUD 完全一样，新东西只有 Agent 层
```

---

## 第一阶段：搭骨架（传统后端部分）

> **目标**：跑通一个能返回 JSON 的 FastAPI 服务

### 第 1 步：创建项目结构

```
super-biz-agent/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 配置管理
│   ├── api/                 # 路由层（= Controller）
│   │   └── __init__.py
│   ├── services/            # 业务逻辑层（= Service）
│   │   └── __init__.py
│   ├── tools/               # Agent 工具层（= CRUD 没有的新层）
│   │   └── __init__.py
│   ├── agent/               # Agent 核心（= CRUD 没有的新层）
│   │   └── __init__.py
│   ├── core/                # 基础设施
│   │   └── __init__.py
│   ├── models/              # Pydantic 数据模型（= CRUD 的 DTO）
│   │   └── __init__.py
│   └── utils/               # 工具函数
│       └── __init__.py
├── pyproject.toml
├── .env
└── README.md
```

**和 CRUD 的区别**：比传统项目多了 `tools/` 和 `agent/` 两个目录。其余结构完全一样。

### 第 2 步：写配置管理（config.py）

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    # 应用
    app_name: str = "SuperBizAgent"
    host: str = "0.0.0.0"
    port: int = 9900

    # LLM - Agent 专属配置
    dashscope_api_key: str = ""
    dashscope_model: str = "qwen-max"

    # 向量数据库 - RAG 专属配置
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # RAG 参数
    rag_top_k: int = 3       # 检索返回几条
    chunk_max_size: int = 800  # 文档切分大小

config = Settings()
```

**面试点**：
- 为什么用 `pydantic-settings` 而不是 `python-dotenv` 直接读？
  - 类型校验（端口不会变成字符串），IDE 自动补全，多环境切换方便。

### 第 3 步：写 FastAPI 入口（main.py）

```python
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.config import config

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时：连接 Milvus
    milvus_manager.connect()
    yield
    # 关闭时：断开 Milvus
    milvus_manager.close()

app = FastAPI(title=config.app_name, lifespan=lifespan)

# 注册路由
app.include_router(health.router, tags=["健康检查"])
app.include_router(chat.router, prefix="/api", tags=["对话"])
app.include_router(file.router, prefix="/api", tags=["文件管理"])
app.include_router(aiops.router, prefix="/api", tags=["AIOps"])
```

**面试点**：
- `lifespan` 的作用？和 `@app.on_event("startup")` 的区别？
  - `lifespan` 是新的推荐方式，支持 async，且能管理资源的完整生命周期。

**到这一步**：访问 `http://localhost:9900/` 能收到 JSON 响应 — 传统后端开发者到这一步 10 分钟搞定。

---

### 第 4 步：写 LLM 工厂（core/llm_factory.py）

> **这是 Agent 开发的第一个"新东西"**：你需要一个能稳定调用的 LLM。

```python
from langchain_openai import ChatOpenAI
from app.config import config

class LLMFactory:
    DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    @staticmethod
    def create_chat_model(model=None, temperature=0.7, streaming=True):
        return ChatOpenAI(
            model=model or config.dashscope_model,
            temperature=temperature,
            streaming=streaming,
            base_url=DASHSCOPE_BASE_URL,
            api_key=config.dashscope_api_key,
        )
```

**面试点**：
- 为什么通过 OpenAI 兼容模式调用而不是用 DashScope 原生 SDK？
  - 解耦。换模型（GLM、DeepSeek、OpenAI）只需改 `base_url` 和 `api_key`，代码一行不动。
  - `ChatOpenAI` 是 LangChain 的标准接口，所有工具绑定、流式输出都基于它。
- `temperature=0` vs `0.7`？
  - 0 = 确定性输出，适合 Planner/Replanner（每次想一样）
  - 0.7 = 有创造性，适合对话回答

**到这一步**：你可以验证 LLM 能不能用：
```python
llm = LLMFactory.create_chat_model()
print(llm.invoke("你好").content)
```

---

## 第二阶段：造工具（Tools 层）

> **工具 = LLM 的手**。LLM 本身只能"想"，有了工具才能"做"。

### 第 5 步：写第一个工具 — 时间工具（tools/time_tool.py）

```python
from datetime import datetime
from zoneinfo import ZoneInfo
from langchain_core.tools import tool

@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取当前时间。当用户询问"现在几点"、"今天几号"时使用。"""
    tz = ZoneInfo(timezone)
    return datetime.now(tz).strftime('%Y-%m-%d %H:%M:%S')
```

**面试点**：
- `@tool` 装饰器做了什么？
  - 把普通函数转成 LangChain 的 `BaseTool` 对象
  - 自动提取函数名 → 工具名，参数类型和默认值 → args_schema，docstring → 工具描述
  - LLM 就是靠工具名和描述来决定"什么时候用这个工具"
- 为什么要写详细的 docstring？
  - LLM 靠它做决策。写"获取时间"太模糊，写"当用户询问现在几点时使用"让 LLM 知道什么时候选它。

### 第 6 步：写知识检索工具（tools/knowledge_tool.py）

> 这个工具让 Agent 能"回忆起"知识库的内容。

```python
from langchain_core.tools import tool
from app.services.vector_store_manager import vector_store_manager
from app.config import config

@tool(response_format="content_and_artifact")
def retrieve_knowledge(query: str) -> tuple:
    """从知识库中检索相关信息来回答问题。
    当用户的问题涉及专业知识、文档内容或需要参考资料时使用。"""
    vector_store = vector_store_manager.get_vector_store()
    docs = vector_store.as_retriever(
        search_kwargs={"k": config.rag_top_k}
    ).invoke(query)

    if not docs:
        return "没有找到相关信息。", []

    context = format_docs(docs)
    return context, docs
```

**面试点**：
- `response_format="content_and_artifact"` 是什么？
  - 让工具返回两个东西：`content`（给 LLM 看的文本）和 `artifact`（原始文档对象，给程序用）
  - 不写这个默认只用 `content`，LLM 只看到文字，看不到文档元数据
- 为什么不直接让 LLM 自己检索，而要通过工具调用？
  - LLM 没有访问数据库的能力，它的"知道"是训练数据的快照
  - 工具调用 = LLM 决定"需要查"，然后你的代码执行"真的去查"，结果喂回 LLM

**到这一步**：你有了两个工具 — `get_current_time` 和 `retrieve_knowledge`。

---

## 第三阶段：RAG 管道（向量化 → 检索）

> 这阶段解决"知识怎么入库"的问题。本质上和 CRUD 入库一样，只是把文字变成向量再存。

### 第 7 步：写嵌入服务（services/vector_embedding_service.py）

```python
from openai import OpenAI
from langchain_core.embeddings import Embeddings

class DashScopeEmbeddings(Embeddings):
    """把文字变成 1024 维向量的服务"""
    def __init__(self, api_key, model="text-embedding-v4", dimensions=1024):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )

    def embed_documents(self, texts):    # 批量向量化（入库用）
        response = self.client.embeddings.create(
            model=self.model, input=texts, dimensions=self.dimensions
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text):         # 单条向量化（查询用）
        response = self.client.embeddings.create(
            model=self.model, input=text, dimensions=self.dimensions
        )
        return response.data[0].embedding
```

**面试点**：
- 为什么要继承 `Embeddings` 基类？
  - LangChain 的 `Milvus` 向量存储只接受实现了 `embed_documents` 和 `embed_query` 的对象。继承基类 = 接口标准化。
- `embed_documents` vs `embed_query` 为什么分两个方法？
  - 有的模型对文档和查询用不同的编码策略（非对称语义搜索），分开两个接口给未来留扩展空间。

### 第 8 步：连接 Milvus（core/milvus_client.py）

```python
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType

class MilvusClientManager:
    VECTOR_DIM = 1024

    def connect(self):
        connections.connect(host="localhost", port="19530")
        if not self._collection_exists():
            self._create_collection()

    def _create_collection(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1024),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8000),
            FieldSchema(name="metadata", dtype=DataType.JSON),
        ]
        schema = CollectionSchema(fields=fields)
        collection = Collection(name="biz", schema=schema)
        # 创建 IVF_FLAT 索引
        collection.create_index("vector", {
            "metric_type": "L2", "index_type": "IVF_FLAT", "params": {"nlist": 128}
        })
```

**面试点**：
- 为什么向量维度是 1024？
  - 由嵌入模型 `text-embedding-v4` 决定，不同模型的输出维度不同（常见有 768、1024、1536）
- `IVF_FLAT` 索引是什么？
  - 一种近似最近邻搜索算法。先把向量分到 nlist（128）个簇，查询时只检索最近的 nprobe（10）个簇内的向量，牺牲一点精度换速度。
- Schema 里 `metadata` 为什么用 JSON 类型？
  - 需要灵活的元数据存储（文件名、章节标题等），且支持 JSON 路径过滤查询。

### 第 9 步：写文档切分服务（services/document_splitter_service.py）

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

class DocumentSplitterService:
    def __init__(self):
        # 第一阶段：按标题切
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2")]
        )
        # 第二阶段：按大小切
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=100
        )

    def split_markdown(self, content, file_path):
        # 先按标题切
        md_docs = self.markdown_splitter.split_text(content)
        # 再按大小切
        docs = self.text_splitter.split_documents(md_docs)
        # 合并太小的碎片（< 300 字符）
        docs = self._merge_small_chunks(docs, min_size=300)
        # 添加元数据
        for doc in docs:
            doc.metadata["_source"] = file_path
            doc.metadata["_file_name"] = Path(file_path).name
        return docs
```

**面试点**：
- 为什么要两阶段切分？直接按大小切不行吗？
  - 直接按大小切会把一个章节的内容切到两个 chunk 里，破坏语义完整性
  - 两阶段 = 先保证"一个章节不散落"，再保证"每个 chunk 不太大"
- overlap（100 字符）是干什么的？
  - 相邻两个 chunk 共享 100 字符，防止一个完整句子被切在边界上，检索时能拼接回去
- 为什么要合并小于 300 字符的 chunk？
  - 太小的 chunk 信息量不足，检索出来也没用。合并减少噪音。

### 第 10 步：向量存储管理器（services/vector_store_manager.py）

```python
from langchain_milvus import Milvus

class VectorStoreManager:
    def _initialize_vector_store(self):
        self.vector_store = Milvus(
            embedding_function=vector_embedding_service,  # 自动调用 embed_documents
            collection_name="biz",
            connection_args={"host": "localhost", "port": "19530"},
            text_field="content",
            vector_field="vector",
        )

    def add_documents(self, documents):
        """批量添加文档，自动向量化"""
        return self.vector_store.add_documents(documents)

    def delete_by_source(self, file_path):
        """删除文件的旧向量（重新上传时用）"""
        collection.delete(f'metadata["_source"] == "{file_path}"')
```

**面试点**：
- `langchain_milvus.Milvus` 和 `pymilvus.Collection` 的区别？
  - `pymilvus.Collection` 是底层 API，写原始向量和查询
  - `langchain_milvus.Milvus` 是高层封装，自动调用 embedding_function、支持 LangChain 的 Document 对象
- 为什么有 `delete_by_source`？
  - 用户可能重新上传同一文件，需要先清掉旧数据，否则检索到重复内容

### 第 11 步：文件上传 API（api/file.py）

```python
@router.post("/upload")
async def upload_file(file: UploadFile):
    content = await file.read()
    # 保存
    with open(f"./uploads/{file.filename}", "wb") as f:
        f.write(content)
    # 索引到向量数据库
    result = vector_index_service.index_single_file(f"./uploads/{file.filename}")
    return {"status": "success", "chunks": result}
```

**这一步和 CRUD 的上传接口完全一样**，唯一区别是"写入数据库"变成了"切分 + 向量化 + 写入 Milvus"。

---

## 第四阶段：第一个 Agent（RAG Agent）

> **这是整个项目最重要的突破点**：第一次让 LLM + 工具 + 循环跑起来。

### 第 12 步：RAG Agent 服务（services/rag_agent_service.py）

```python
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

class RagAgentService:
    def __init__(self):
        self.model = ChatQwen(model="qwen-max", api_key=..., temperature=0.7)
        self.tools = [retrieve_knowledge, get_current_time]
        self.checkpointer = MemorySaver()

        # ★ 一行代码创建 Agent
        self.agent = create_agent(
            self.model,
            tools=self.tools,
            checkpointer=self.checkpointer,
        )

    async def query(self, question: str, session_id: str) -> str:
        messages = [
            SystemMessage(content="你是一个专业的AI助手..."),
            HumanMessage(content=question)
        ]
        result = await self.agent.ainvoke(
            input={"messages": messages},
            config={"configurable": {"thread_id": session_id}},
        )
        return result["messages"][-1].content
```

**面试点（重点！）**：
- `create_agent` 做了什么？
  - 它内部创建了一个 LangGraph 图，自动包含 Agent Loop：
    ```
    LLM 思考 → 判断是否需要工具
      → 需要：执行工具 → 结果喂回 LLM → 继续思考
      → 不需要：直接生成回答 → 结束
    ```
  - 你不需要手动写"判断、调用、回喂"这些逻辑

- `MemorySaver` / `checkpointer` 是什么？
  - 基于 `thread_id`（会话 ID）持久化对话历史的组件
  - 同一个 `thread_id` 的对话会积累，新消息追加到旧消息后面
  - 支持 `get_state`（读取历史）、`delete_thread`（清空历史）
  - 项目里是内存版，生产环境换成数据库版（SQLite/Postgres）

- `configurable` 里的 `thread_id` 做了什么？
  - 相当于数据库的 `session_id` 字段
  - 同一个 `thread_id` 的请求共享上下文，Agent "记得"刚才说了什么

### 第 13 步：Chat API + 流式（api/chat.py）

```python
@router.post("/chat")
async def chat(request: ChatRequest):
    answer = await rag_agent_service.query(request.question, request.id)
    return {"code": 200, "data": {"answer": answer}}

@router.post("/chat_stream")
async def chat_stream(request: ChatRequest):
    async def event_generator():
        async for chunk in rag_agent_service.query_stream(request.question, request.id):
            yield {"event": "message", "data": json.dumps(chunk)}
    return EventSourceResponse(event_generator())
```

**面试点**：
- 流式 SSE 和非流式的区别？
  - 非流式：等 LLM 全部生成完，一次性返回 → 用户等几十秒
  - 流式：LLM 生成一个字就推送一个字 → 用户看到打字效果
- 为什么用 SSE 而不是 WebSocket？
  - SSE 单向就够了（服务器→客户端），比 WebSocket 简单。前端用 `EventSource` 原生支持。

---

## 第五阶段：MCP 远程工具

> **MCP（Model Context Protocol）= 工具可以独立部署为远程服务**，主应用通过 HTTP 远程调用。

### 第 14 步：写 MCP 服务器（mcp_servers/cls_server.py）

```python
from fastmcp import FastMCP

mcp = FastMCP("CLS")

@mcp.tool()
def search_log(topic_id: str, start_time: int, end_time: int, query: str = None) -> dict:
    """搜索日志。用于查询指定服务的运行日志。"""
    # 实际调用 CLS API 或返回 mock 数据
    return {"topic_id": topic_id, "logs": [...], "total": 10}

@mcp.tool()
def search_topic_by_service_name(service_name: str) -> dict:
    """根据服务名称搜索日志主题。"""
    ...

if __name__ == "__main__":
    mcp.run(transport="streamable-http", port=8003)
```

### 第 15 步：MCP 客户端（agent/mcp_client.py）

```python
from langchain_mcp_adapters import MultiServerMCPClient

async def get_mcp_client_with_retry():
    client = MultiServerMCPClient({
        "cls": {"url": "http://localhost:8003/mcp", "transport": "streamable-http"},
        "monitor": {"url": "http://localhost:8004/mcp", "transport": "streamable-http"},
    }, tool_interceptors=[retry_interceptor])
    return client
```

然后在 RAG Agent 初始化时加载 MCP 工具：

```python
mcp_client = await get_mcp_client_with_retry()
mcp_tools = await mcp_client.get_tools()
all_tools = self.tools + mcp_tools  # 本地工具 + 远程工具
self.agent = create_agent(self.model, tools=all_tools, ...)
```

**面试点**：
- 为什么要用 MCP？
  - 解耦。日志查询工具独立部署，可以单独更新/扩容
  - 安全。工具服务运行在沙箱里，不直接访问主应用数据库
  - 多语言。CLS Server 可以用 Go/Rust 写，MCP 协议统一
- `retry_interceptor` 做了什么？
  - 指数退避重试（1s → 2s → 4s），最多 3 次
  - 失败不抛异常，返回错误信息给 LLM，让 LLM 自行决定怎么办

---

## 第六阶段：AIOps 智能诊断（Plan-Execute-Replan）

> 这是 Agent 能力从"问答"跃升到"自主决策"的关键。对应 LangGraph 官方教程的 Plan-Execute-Replan 模式。

### 整体流程

```
用户输入："payment-api CPU 95% 告警"
        ↓
┌─ Planner（规划）────────────────────────────┐
│ 1. 先查知识库 → 找到 payment-api 曾因慢SQL 告警   │
│ 2. 查看可用工具 → search_log, query_cpu, ...     │
│ 3. LLM 生成结构化计划（Pydantic 输出）:            │
│   ["查询 CPU 指标",                            │
│    "查询内存指标",                              │
│    "搜索错误日志",                              │
│    "检查数据库连接池",                          │
│    "综合分析给根因"]                            │
└──────────────────────────────────────────────┘
        ↓
┌─ Executor（执行）───────────────────────────┐
│ 取 plan[0]："查询 CPU 指标"                    │
│ LLM.bind_tools(all_tools) → 调 query_cpu     │
│ ToolNode 自动执行 → 返回结果                    │
│ 更新状态：plan 去掉第一步，past_steps 追加一条     │
│ 结果：CPU 从 14:28 飙升到 95%                  │
└──────────────────────────────────────────────┘
        ↓
┌─ Replanner（重新评估）──────────────────────┐
│ 检查：已执行 1 步，还有 4 步                    │
│ 决定：continue → 回到 Executor                │
│                                              │
│ ... 执行第2步（内存）、第3步（日志）...          │
│                                              │
│ 第3轮后发现慢SQL，信息已足够                     │
│ 决定：respond → 生成最终诊断报告                 │
└──────────────────────────────────────────────┘
        ↓
    最终报告（SSE 流式输出）
```

### 第 16 步：定义状态（agent/aiops/state.py）

```python
from typing import TypedDict, Annotated
import operator

class PlanExecuteState(TypedDict):
    input: str                                        # 用户输入
    plan: list[str]                                   # 当前执行计划
    past_steps: Annotated[list[tuple], operator.add]  # 已完成的步骤（★追加式更新）
    response: str                                     # 最终报告
```

**面试点（重点！）**：
- `Annotated[list, operator.add]` 是什么？
  - LangGraph 的核心机制。每个节点返回的 `past_steps` 会用 `operator.add`（列表拼接）追加到现有值上，不会覆盖
  - 如果不加这个注解，默认行为是覆盖（直接替换）
  - 这是 LangGraph 区别于 LangChain 的关键特性：有状态流转

### 第 17 步：Planner 节点（agent/aiops/planner.py）

```python
class Plan(BaseModel):
    steps: list[str] = Field(description="要执行的步骤列表")

async def planner(state: PlanExecuteState):
    # 1. 先查知识库
    experience = await retrieve_knowledge.ainvoke({"query": state["input"]})

    # 2. 获取可用工具列表
    all_tools = local_tools + await mcp_client.get_tools()
    tools_desc = format_tools_description(all_tools)

    # 3. LLM 生成计划（结构化输出）
    llm = ChatQwen(model="qwen-max", temperature=0)
    plan = await (planner_prompt | llm.with_structured_output(Plan)).ainvoke({
        "messages": [("user", state["input"])],
        "tools_description": tools_desc,
        "experience_context": experience
    })
    return {"plan": plan.steps}
```

**面试点**：
- `with_structured_output(Plan)` 是什么？
  - LangChain 的功能，强制 LLM 按 Pydantic 模型输出 JSON
  - 底层是 OpenAI 的 Function Calling / JSON Mode
  - 比正则解析 LLM 文本可靠得多，不用写脆弱的 `.find("{")` 代码
- 为什么 Planner 的 temperature=0？
  - 规划需要确定性，每次对同一个问题应该生成相似的步骤
  - 回答问题时 temperature=0.7 可以有创造性

### 第 18 步：Executor 节点（agent/aiops/executor.py）

```python
async def executor(state: PlanExecuteState):
    step = state["plan"][0]  # 取第一步

    # 绑定工具
    llm_with_tools = llm.bind_tools(all_tools)

    # LLM 决定是否调工具
    llm_response = await llm_with_tools.ainvoke([HumanMessage(content=step)])

    if llm_response.tool_calls:
        # ★ ToolNode 自动执行工具调用
        tool_node = ToolNode(all_tools)
        tool_results = await tool_node.ainvoke({"messages": [llm_response]})
        # 把工具结果再喂给 LLM 生成最终回答
        final = await llm_with_tools.ainvoke([llm_response, *tool_results])

    return {
        "plan": state["plan"][1:],              # 移除第一步
        "past_steps": [(step, final.content)],  # 追加执行记录
    }
```

**面试点**：
- `bind_tools` 做了什么？
  - 把工具列表转成 Function Calling 格式注入 LLM 请求
  - LLM 收到请求后可以返回 `tool_calls`，告诉你要调哪个工具、什么参数
- `ToolNode` 做了什么？
  - 接收 LLM 返回的 `tool_calls`，自动执行对应的 Python 函数，返回结果
  - 你不需要写 `if tool_name == "search_log": ...` 的分发逻辑

### 第 19 步：Replanner 节点（agent/aiops/replanner.py）

> 这是 Agent 的"大脑中的安全意识"。

```python
class Act(BaseModel):
    action: str  # "continue" | "replan" | "respond"
    new_steps: list[str] = []  # replan 时的新步骤

async def replanner(state: PlanExecuteState):
    past_count = len(state["past_steps"])

    # ★ 硬性安全限制
    if past_count >= 8:
        return await _generate_response(state, llm)
    if past_count >= 5:
        # 强倾向 respond，禁止 replan

    # LLM 决策
    act = await (replanner_prompt | llm.with_structured_output(Act)).ainvoke({
        "messages": [
            ("user", f"原始任务: {state['input']}"),
            ("user", f"已执行步骤: {summarize(state['past_steps'])}"),
            ("user", f"剩余计划: {state['plan']}"),
        ]
    })

    if act.action == "respond":
        return await _generate_response(state, llm)
    elif act.action == "replan":
        return {"plan": act.new_steps}  # 替换剩余计划
    else:
        return {}  # continue，不改变状态
```

**面试点（重点！）**：
- 为什么需要硬性安全限制（max 8 步）？
  - LLM 可能产生幻觉，不断说"需要再查一个信息"，导致无限循环
  - 硬限制 = 兜底机制，不管 LLM 怎么想，到上限就强制结束
  - Agent 开发的重要原则：**永远不信任 LLM 的判断**
- `continue` / `replan` / `respond` 三种决策的区别？
  - `continue`：当前计划走得通，继续执行下一步
  - `replan`：当前计划有问题，重新规划（比如前几步发现线索指向不同方向）
  - `respond`：信息够了，生成最终报告

### 第 20 步：组装 StateGraph（services/aiops_service.py）

```python
from langgraph.graph import StateGraph, END

class AIOpsService:
    def _build_graph(self):
        workflow = StateGraph(PlanExecuteState)

        # 添加节点
        workflow.add_node("planner", planner)
        workflow.add_node("executor", executor)
        workflow.add_node("replanner", replanner)

        # 定义边
        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "executor")
        workflow.add_edge("executor", "replanner")

        # ★ 条件边：根据 replanner 的决策决定下一步
        workflow.add_conditional_edges(
            "replanner",
            lambda s: END if s.get("response") else "executor",
        )

        return workflow.compile(checkpointer=MemorySaver())
```

**面试点**：
- `add_edge` vs `add_conditional_edges`？
  - `add_edge`：固定流转 A→B
  - `add_conditional_edges`：根据状态决定 A→B 还是 A→C
  - 这就是 Agent 的"决策点"在代码层面的体现
- 这个图和 `create_agent` 的图有什么区别？
  - `create_agent` 是 LangGraph 内置的简单 Agent 图（LLM → 工具 → LLM → 回答），你不需要写节点
  - `StateGraph` 是自定义图，每个节点的逻辑你完全控制，适合复杂决策场景

---

## 第七阶段：串联全局（main.py 的完整面貌）

```python
# main.py — 最终形态

from fastapi import FastAPI
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    milvus_manager.connect()       # 启动时连向量数据库
    yield
    milvus_manager.close()         # 关闭时断开

app = FastAPI(title="SuperBizAgent", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"])
app.include_router(health.router, tags=["健康检查"])
app.include_router(chat.router, prefix="/api", tags=["RAG对话"])
app.include_router(file.router, prefix="/api", tags=["文件管理"])
app.include_router(aiops.router, prefix="/api", tags=["AIOps智能运维"])
app.mount("/static", StaticFiles(directory="static"), name="static")
```

**路由表**：

| 路由 | 方法 | 作用 | 是 CRUD 还是 Agent |
|------|------|------|-------------------|
| `/` | GET | 返回前端页面 | CRUD |
| `/docs` | GET | Swagger 文档 | CRUD |
| `/api/health` | GET | 健康检查 | CRUD |
| `/api/upload` | POST | 上传文档 | CRUD |
| `/api/index_directory` | POST | 索引目录 | CRUD |
| `/api/chat` | POST | 同步对话 | **Agent** |
| `/api/chat_stream` | POST | 流式对话 | **Agent** |
| `/api/chat/clear` | POST | 清空会话 | Agent 的记忆管理 |
| `/api/chat/session/{id}` | GET | 查询会话历史 | Agent 的记忆管理 |
| `/api/aiops` | POST | 故障诊断 | **Agent** |

---

## 数据流全景图（把所有层串起来）

```
                    ┌──────────────────────┐
                    │      用户/前端        │
                    │  (static/index.html) │
                    └──────┬───────────────┘
                           │ HTTP Request
                    ┌──────▼───────────────┐
                    │    API 层（路由）     │ ← Pydantic 校验入参
                    │  chat.py / aiops.py  │
                    └──────┬───────────────┘
                           │
                    ┌──────▼───────────────┐
                    │    Service 层（编排）  │ ← 管理会话、组装图
                    │  rag_agent_service   │
                    │  aiops_service       │
                    └──────┬───────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │ LLM 思考  │ │ 工具调用  │ │ 状态管理 │
        │ ChatQwen │ │ @tool    │ │ StateGraph│
        │ (大脑)    │ │ (手)     │ │ (循环)    │
        └──────────┘ └────┬─────┘ └──────────┘
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │ 本地工具   │ │ MCP远程  │ │ 向量检索  │
        │ time     │ │ cls      │ │ Milvus  │
        │ knowledge│ │ monitor  │ │ 相似度搜索│
        └──────────┘ └──────────┘ └──────────┘
```

---

## Agent 开发的核心设计原则（面试必问）

### 1. 永远不信任 LLM
- Planner 可能规划废话步骤 → 用硬上限（max 8 步）兜底
- Executor 可能调错工具 → 用 `retry_interceptor` 和错误返回值兜底
- Replanner 可能一直不结束 → 用 `>=5 步倾向结束` + `>=8 步强制结束` 兜底

### 2. 结构化输出
- 永远用 `with_structured_output(PydanticModel)` 而不是正则解析 LLM 文本
- Planner 输出 `Plan(steps=[])`、Replanner 输出 `Act(action="respond")`

### 3. 工具体系要分层
- **本地工具**：和主应用一起部署，适合简单/高频操作
- **MCP 远程工具**：独立部署，适合复杂/有安全要求/多语言实现的操作

### 4. 先简单后复杂
- 先用 `create_agent` 快速验证 Agent 可行性
- 验证通过后再用 `StateGraph` 定制复杂决策流程
- 不要一开始就写自定义图

### 5. Prompt 是"代码"
- Prompt 写不好，Agent 就做不好
- 要用明确的条件语句（"当...时"、"如果...则..."）
- 要给优先级（"优先结束 > 保持不变 > 调整计划"）

---

## 高频面试问题汇总

| 问题 | 答案要点 |
|------|---------|
| Agent 和传统后端的本质区别？ | 传统：写死路径。Agent：给工具和规则让 LLM 自己规划 |
| `create_agent` 内部做了什么？ | 创建 LangGraph 图，包含 LLM→工具→LLM 的自动循环 |
| `StateGraph` 是什么？ | LangGraph 的状态机，手动定义节点和边，适合复杂决策 |
| `Annotated[list, operator.add]` 的作用？ | 追加式更新而非覆盖，LangGraph 核心机制 |
| `bind_tools` 做了什么？ | 把工具列表注入 LLM 请求，让 LLM 能返回 tool_calls |
| `ToolNode` 是什么？ | 自动执行 LLM 请求的工具调用，不需要手动分发 |
| `MemorySaver` 是什么？ | 基于 thread_id 的会话记忆组件，持久化对话历史 |
| `with_structured_output` 是什么？ | 强制 LLM 按 Pydantic 模型输出 JSON |
| MCP 是什么？为什么用？ | Model Context Protocol，让工具独立部署为远程服务 |
| 为什么要文档两阶段切分？ | 先按标题保证语义完整性，再按大小控制 chunk 体积 |
| Agent 安全边界怎么写？ | 硬上限兜底（max steps）+ 软上限倾向结束 + 条件边判断 |
| 从 0 到 1 怎么搭建？ | 搭骨架→造工具→RAG管道→简单Agent→加流式/MCP→复杂Agent |

---

## 30 个文件职责速查（按开发顺序）

| # | 文件 | 阶段 | 职责 | 一句话 |
|---|------|------|------|--------|
| 1 | `.env` | 骨架 | 环境变量 | API Key、数据库地址 |
| 2 | `pyproject.toml` | 骨架 | 依赖管理 | pip install 装什么 |
| 3 | `app/config.py` | 骨架 | 配置 | 读取 .env，全校验 |
| 4 | `app/main.py` | 骨架 | 入口 | 创建 FastAPI，挂路由 |
| 5 | `app/core/llm_factory.py` | 骨架 | LLM工厂 | 创建大模型实例 |
| 6 | `app/tools/time_tool.py` | 工具 | 时间工具 | `@tool` 装饰器范例 |
| 7 | `app/tools/knowledge_tool.py` | 工具 | 知识检索工具 | 查向量库返回上下文 |
| 8 | `app/tools/__init__.py` | 工具 | 工具导出 | 统一导出给外部用 |
| 9 | `app/services/vector_embedding_service.py` | RAG | 嵌入服务 | 文字→1024维向量 |
| 10 | `app/core/milvus_client.py` | RAG | Milvus客户端 | 连接/建表/索引 |
| 11 | `app/services/vector_store_manager.py` | RAG | 向量存储管理 | 增删查文档 |
| 12 | `app/services/document_splitter_service.py` | RAG | 文档切分 | 两阶段：标题→大小 |
| 13 | `app/services/vector_index_service.py` | RAG | 索引服务 | 读文件→切→存 |
| 14 | `app/services/vector_search_service.py` | RAG | 搜索服务 | 查向量→返回文档 |
| 15 | `app/services/rag_agent_service.py` | Agent | RAG Agent | ★ create_agent 核心 |
| 16 | `app/models/request.py` | 模型 | 请求模型 | ChatRequest 等 |
| 17 | `app/models/response.py` | 模型 | 响应模型 | ChatResponse 等 |
| 18 | `app/models/aiops.py` | 模型 | AIOps模型 | DiagnosisResponse |
| 19 | `app/models/document.py` | 模型 | 文档模型 | DocumentChunk |
| 20 | `app/api/health.py` | API | 健康检查 | GET /api/health |
| 21 | `app/api/chat.py` | API | 对话接口 | 同步+流式+会话管理 |
| 22 | `app/api/file.py` | API | 文件接口 | 上传+批量索引 |
| 23 | `mcp_servers/cls_server.py` | MCP | CLS日志服务 | 远程工具：日志查询 |
| 24 | `mcp_servers/monitor_server.py` | MCP | 监控服务 | 远程工具：CPU/内存 |
| 25 | `app/agent/mcp_client.py` | MCP | MCP客户端 | 连接远程工具+重试 |
| 26 | `app/agent/aiops/state.py` | AIOps | 状态定义 | PlanExecuteState |
| 27 | `app/agent/aiops/planner.py` | AIOps | 规划节点 | 生成执行计划 |
| 28 | `app/agent/aiops/executor.py` | AIOps | 执行节点 | 执行一步+调工具 |
| 29 | `app/agent/aiops/replanner.py` | AIOps | 重新评估 | 继续/重规划/结束 |
| 30 | `app/services/aiops_service.py` | AIOps | AIOps服务 | ★ 组装StateGraph |
| 31 | `app/agent/aiops/utils.py` | AIOps | 工具函数 | 格式化工具描述 |
| 32 | `app/api/aiops.py` | API | AIOps接口 | SSE流式诊断 |
| 33 | `app/utils/logger.py` | 工具 | 日志 | Loguru配置 |

---

## 记忆口诀

```
骨架搭好再开工（FastAPI + 配置 + LLM）
工具两个先练手（@tool 装饰器）
RAG 管道四件套（嵌入→连接→切分→存储）
一行代码出 Agent（create_agent）
流式 MCP 加进来（SSE + 远程工具）
最后 AIOps 自定义（Planner→Executor→Replanner）
硬上限来兜底，结构化输出才靠谱
```

---

## 和传统 CRUD 的最终对比

```
传统 CRUD 你工作量的分布：
  API 路由 10% | Service 业务逻辑 60% | 数据库操作 20% | 校验/模型 10%

Agent 开发你工作量的分布：
  API 路由 10% | 工具定义 15% | Prompt 编写 20% | Agent 循环 25% | 安全边界 10% | RAG 管道 10% | 校验/模型 10%
```

**最大的变化**：原来你 60% 的时间在写 if-else 业务逻辑，现在 25% 在写 Prompt + 设计 Agent 循环。
