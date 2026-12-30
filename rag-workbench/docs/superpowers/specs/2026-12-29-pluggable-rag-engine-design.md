# 可替换 RAG 引擎接口设计

日期：2026-12-29 · 状态：待批准

## 1. 为什么要做

LightRAG 是一套完整实现，也是一个**过时的选择**。后续要换成 agenticRAG、OAG、
weknora 这类能力更强的方案，而现在换不动的根本原因是：**切分、抽取、入库、检索焊死在
一个调用里**。

`LightRAGEngine.insert()`（`rag_ingest/lightrag/engine.py:199`）一次完成三件事：
用它自己的 tokenizer 切片、调 `extract_entities` 抽实体关系、写 Milvus 与 Neo4j。
`routes.py:336` 的检索则直接 `lightrag_engine.get_engine()`，`mode` 参数
（`mix`/`local`/`global`）是 LightRAG 的私有概念。换引擎意味着重写这两处及它们上游。

目标：把这四件事拆成六个有明确签名的接口，LightRAG 变成其中一个实现。接入新引擎
等于写一个新适配器，不改调用方。

### 非目标

- **不实现任何新引擎**。本次只交付契约、注册表、路由器与 LightRAG 适配器。
- **不改前端交互**。检索模式的三个中性值映射到现有选择器。
- **不动存储端口层**（`rag_storage/ports/`）。它已经是什么都对的底座（见 §4.3）。
- **function call 包装不在本仓库**。只覆盖检索（见 §2）；包装层属于 agent 服务，
  契约层不为它引入任何依赖。

## 2. 谁在调用这些接口

三个调用方：

| 调用方 | 用途 |
|---|---|
| `rag_split`（切分服务） | `chunk()` |
| `rag_ingest`（入库服务） | `extract_graph()`、`write_vectors()`、`write_graph()`、`search_*()` |
| **未来的 agent 服务** | **只有两个检索接口**，经 function call |

**全部同步**（已确认）。异步 job 是上层编排：`POST /v1/jobs` 提交后轮询，这个形状对
agent 不友好——agent 调一次工具就等结果。

**function call 只覆盖检索**（已确认，2026-12-29 调整）。`search_vectors` 与
`search_hybrid` 会有一个 MCP tool / function schema 的薄包装；切分与入库不暴露给
agent。理由：检索是"一问一答"，天然适合工具调用；切分入库是长任务 + 文件上传，
agent 做这两件事要走异步轮询和 multipart，收益远低于成本。**六个接口仍然全部同步**，
所以将来若要放开切分入库，包装层不用改。

这也意味着契约层**不需要为 function call 做任何让步**：不引入 agent 框架的依赖，
不把 tool schema 写进 `rag_core`。包装层属于 agent 服务自己。

## 3. 六个接口

契约放在 `rag_core/engine_api.py`。`rag_core` 不 import 任何兄弟包，所以未来
`rag_ingest/engines/agentic_rag/` 可以自由依赖它，边界的静态断言
（`tests/control/test_layout.py`）不受影响。

```python
# rag_core/engine_api.py

class Slice(NamedTuple):
    index: int
    content: str
    tokens: int | None       # 字符切分器不填
    page: int | None
    section: str | None

class Entity(NamedTuple):
    id: str
    name: str
    type: str
    description: str

class Relation(NamedTuple):
    source: str
    target: str
    description: str
    weight: float

class GraphExtraction(NamedTuple):
    entities: list[Entity]
    relations: list[Relation]

class Document(NamedTuple):
    doc_id: str
    filename: str
    collection: str          # 该引擎的向量集合名
    bucket: str              # 该引擎的原件 bucket
    embedding_model: str

class RetrievalMode(str, Enum):
    VECTOR = "vector"
    GRAPH  = "graph"
    HYBRID = "hybrid"

class Hit(NamedTuple):
    chunk_id: str
    score: float
    doc_id: str
    doc_name: str
    content: str
    chunk_index: int | None
```

### 3.1 切分

```python
def chunk(self, text: str, *, size: int, overlap: int) -> list[Slice]:
    """把文本切成片。size/overlap 的单位由 `capabilities.chunk_unit` 指明。"""
```

`chunk_unit` 存在能力声明里（§3.7），因为 LightRAG 是 token、未来引擎可能是字符。
**调用方不必知道单位**，只需把用户设的值原样传下去。

### 3.2 图谱提取

```python
def extract_graph(self, document: Document, slices: list[Slice]) -> GraphExtraction:
    """从切片中抽取实体与关系。只读，不写任何库。"""
```

**关键约束：纯函数式**。`extract_graph` 不得写存储——写是 3.3/3.4 的职责。这样同一份
抽取结果可以写进不同后端，也便于测试（给定切片，断言实体）。

### 3.3 / 3.4 入库

```python
def write_vectors(self, document: Document, slices: list[Slice]) -> int:
    """嵌入切片并写入 `document.collection`。返回写入条数。"""

def write_graph(self, document: Document, extraction: GraphExtraction) -> int:
    """把抽取结果写入图谱。返回写入节点数。"""
```

拆开的好处不只是"接口干净"：**向量和图谱可以分别重写**。今天的 LightRAG 做不到——重写
向量必然重跑抽取，白白再花一遍 LLM 成本。

### 3.5 / 3.6 检索

```python
def search_vectors(self, query: str, *, collection: str,
                   top_k: int) -> list[Hit]:
    """纯向量相似检索。"""

def search_hybrid(self, query: str, *, collection: str, workspace: str,
                  mode: RetrievalMode, top_k: int) -> list[Hit]:
    """图谱 + 向量融合检索。`mode=VECTOR` 时退化为 3.5。"""
```

**`RetrievalMode` 是中性值**（已确认）。引擎自己映射到自家机制——LightRAG 的
`hybrid` → 它的 `mix`，`graph` → `local`，其他引擎各有对应。**否则换引擎时前端的
选择器要跟着重写一遍**，那正是要避免的。

`workspace` 是图谱命名空间。不是所有引擎都有这个概念（纯向量库就没有），不支持的引擎
忽略它。

### 3.7 能力声明

```python
@dataclass(frozen=True)
class EngineCapabilities:
    name: str                  # "lightrag" / "agentic-rag" / ...
    chunk_unit: str            # "token" | "char"
    supports_graph: bool       # 图谱提取 + 写入是否可用
    supports_hybrid: bool      # 3.6 是否有实质实现
    modes: tuple[RetrievalMode, ...]   # 该引擎接受哪些模式
```

**为什么加这个**（偏离"六个全部强制实现"的字面要求，需你确认）：

agenticRAG 这类端到端 agent 引擎**可能根本没有"独立的图谱提取"这一步**——它内部
也许用的是完全不同的机制。硬要求它实现 `extract_graph`，只能得到一个 `raise
NotImplementedError` 的空实现。声明能力让调用方**提前**知道，比运行时崩溃好。

`RAGEngine` 的六个方法仍然全部是抽象方法（硬契约）；`capabilities` 告诉调用方哪些
值得调、传什么模式。`supports_graph=False` 的引擎其 `extract_graph` 应当抛
`EngineUnsupported`，而不是静默返回空。

## 4. 多引擎路由

这是本次设计里最容易被低估的部分。

### 4.1 文档是哪个引擎建的，就只能用那个引擎查

LightRAG 建的索引，agenticRAG 读不出来——两套不同的存储结构。所以：

- `documents.engine` 记录事实（谁建的）
- 检索请求可以指定引擎
- **不指定时按文档路由**

### 4.2 注册表与路由器

```python
# rag_ingest/engines/__init__.py
class EngineRegistry:
    def register(self, engine: RAGEngine) -> None
    def get(self, name: str) -> RAGEngine          # 未知名字抛 EngineNotFound
    def names(self) -> list[str]
    def default(self) -> RAGEngine                  # DEFAULT_ENGINE，默认 lightrag

class EngineRouter:
    def for_document(self, doc_id: str) -> RAGEngine
        """读 documents.engine；缺失则默认引擎。"""
    def for_query(self, *, engine: str | None, doc_ids: list[str] | None) -> RAGEngine
        """显式指定 > 文档所属 > 默认。doc_ids 跨引擎时拒绝（400）。"""
```

**跨引擎混合检索明确不支持**：一次查询落到两个引擎，两套分数不可比，融合没有意义。
`for_query` 遇到跨引擎的 `doc_ids` 直接拒绝并说明原因，好过返回一个可疑的排序。

### 4.3 存储端口层不重写

`rag_storage/ports/` 已提供 `vectors()`（`ensure`/`upsert`/`search`/`delete_document`）
和 `graphs()`（`upsert_nodes`/`upsert_edges`/`subgraph`/`popular`/`workspaces`）。

**新引擎的适配器应当直接用这些端口**，而不是各自连 SDK。LightRAG 是例外——它的存储
是 SDK 直连（AGENTS.md 记录了原因：网关缺少自定义列、按条件删向量等能力）。这个例外
在适配器内部消化，不上浮到契约。

## 5. 接口放哪、包怎么分

```
rag_core/engine_api.py          ← 契约：Slice/Entity/.../RAGEngine/RetrievalMode
rag_core/engines.py             ← 保留：存储名映射（bucket/collection 命名）
rag_ingest/engines/__init__.py  ← 注册表 + 路由器
rag_ingest/engines/lightrag/    ← LightRAG 适配器（六方法实现）
    adapter.py                  ←   RAGEngine 实现
    chunking.py                 ←   chunk()：chunking_by_fixed_token
    extraction.py               ←   extract_graph()：extract_entities
    writing.py                  ←   write_vectors()/write_graph()
    searching.py                ←   search_vectors()/search_hybrid()
rag_ingest/strategies/          ← 保留：IndexStrategy 协议（入库编排层）
```

**为什么保留 `strategies/`**：它是"一个文档怎么入库"的编排，调用 `RAGEngine` 的
2/3/4 三个方法并记录进度。它和 `RAGEngine` 是两个层次——前者是流程，后者是能力。
`lightrag_graph.py` 会变成 `LightRAGStrategy`，内部改用适配器而不是直接调
`lightrag_ingest.index_document_lightrag`。

## 6. LightRAG 适配器的实际工作量

这是全篇最该看清的一段：**拆开 LightRAG 的 `insert` 是可行的，但不是免费的**。

| 方法 | 实现依据 | 难度 |
|---|---|---|
| `chunk` | `chunking_by_fixed_token`（已确认可独立调用） | 低 |
| `extract_graph` | `extract_entities(chunks, global_config, ...)`（已确认可独立调用） | **中** |
| `write_vectors` | LightRAG 的 `MilvusVectorDBStorage` 或直接用 `vectors()` 端口 | **中** |
| `write_graph` | 同上，Neo4j storage 或 `graphs()` 端口 | **中** |
| `search_vectors` | `rag.aquery(..., mode="naive")` 或直接 `vectors().search` | 低 |
| `search_hybrid` | `answer_with_sources(..., mode=映射)` | 低 |

**难点在 2/3/4**：LightRAG 的 `extract_entities` 需要 `global_config`、`llm_response_cache`、
`text_chunks_storage` 等一堆构造期对象。要单独调它，得先从引擎实例里把这些取出来。

### 6.1 探查结论（2026-12-29，已实机验证）

**主路可行，不需要退路。** `LightRAG._process_extract_entities(chunk)` 正是我们要
的形状——它是实例方法，内部取齐 `global_config` / `llm_response_cache` /
`text_chunks_storage`，**只抽取并返回候选集，不写任何库**（写入在调用方的 stage 3）。

实机跑通一次（1 个切片，返回 4 个实体 + 3 个关系）：

```
Chunk 1 of 1 extracted 4 Ent + 3 Rel
returned type: list  len: 1
  [0] type=tuple
      part0: dict 4      ← 实体
      part1: dict 3      ← 关系
```

返回 `[(entities: dict, relations: dict), ...]`，每条对应一个切片。所以适配器的
`extract_graph` 就是：构造 chunk dict → 提交到引擎自己的 loop → 把 dict 转成
`Entity` / `Relation`。**不需要拦截写入，也不需要跑整条 pipeline。**

两点实现须知：

1. **必须走引擎的 loop 线程**（`engine._run(coro)`）。引擎禁止从自己的线程驱动，
   这是既有约束。
2. **探查时观察到缓存写入告警**：`Cannot record cache references on missing chunk`。
   原因是探测脚本只构造了内存里的 chunk dict、没有先把切片写进 `text_chunks` 存储。
   适配器里真正的实现应当先把切片登记到 `text_chunks`（`_process_extract_entities`
   的调用方在 stage 1 就是这么做的），否则每次抽取都会重跑 LLM。

**写库（3/4）仍需单独实现**：`write_graph` 可以用 LightRAG 的 `_merge_nodes_and_edges`，
也可以直接走 `graphs()` 端口；`write_vectors` 同理走 `vectors()` 端口。这两条不在
探查范围内，实现时再定。

## 7. 与现有代码的关系

| 现有 | 变化 |
|---|---|
| `rag_ingest/lightrag/engine.py` | 保留为**内部实现**，不再被 `routes.py` 直接调用 |
| `rag_ingest/routes.py:336` `get_engine()` | 改为 `router.for_query(...)` |
| `rag_ingest/routes.py` 的 `mode` 参数 | 接受 `RetrievalMode` 三个值 + 保留 LightRAG 旧值映射 |
| `rag_ingest/strategies/lightrag_graph.py` | 改为调用适配器 |
| `documents.engine` | 参与路由（现在只写不读） |
| 前端检索模式选择器 | 五个 LightRAG 值 → 三个中性值（**本次不改**，见非目标） |

## 8. 测试策略

- **契约测试**：一个 `FakeEngine` 实现六方法，证明注册表/路由器只依赖契约。
  `tests/ingest/test_engine_contract.py`。
- **路由测试**：文档属于 A 引擎时查 B 被拒绝；跨引擎 `doc_ids` 被拒绝 400。
- **适配器等价测试**：LightRAG 适配器的 `search_hybrid(HYBRID)` 与现有
  `answer_with_sources(mode="mix")` 结果一致——**这是拆解不破坏行为的证据**。
- **能力测试**：`supports_graph=False` 的引擎，`extract_graph` 抛
  `EngineUnsupported` 而非静默返回空。

## 9. 实施顺序（已完成，2026-12-30）

1. ✅ **探查 LightRAG 拆解可行性** — 结论见 §6.1，主路可行。
2. ✅ `rag_core/engine_api.py` + 契约测试（10 个）。
3. ✅ `EngineRegistry` / `EngineRouter` + 测试（12 个）。
4. ✅ LightRAG 适配器六方法，逐方法 TDD，每步跑全量。
5. ✅ `routes.py` 改用路由器，答案在服务层合成。
6. ✅ 文档更新。

### 实施中的三处调整（与最初的计划不同）

**一、存储归属改成"适配器自持"（A1）。** 最初计划让 LightRAG 继续写它的 SDK
storage、适配器只做包装。实施时发现那会造成两套 id 体系：端口层是
`<doc_id>-<index>`，LightRAG 是 `<doc_id>-chunk-<NNN>`，同一个集合里混用会让
检索"查不到"看起来像"空索引"。于是读写都走端口层，LightRAG 只剩切分与抽取。

代价是**检索也必须自己实现**——LightRAG 的 `aquery` 读它自己的 KV，而写入不再
填充它们。这就是 `search_hybrid` 从"映射到 LightRAG 的 mix"变成"端口层自实现"的
原因。

**二、`search_hybrid` 的 GRAPH 模式弱于 LightRAG 的 `local`。** `local` 沿
"实体→切片"链接走，而 `VectorRow` 没有这个字段。现在的做法是：图谱搜到实体名 →
拼进查询 → 再搜向量。要补上需要给 `VectorRow` 加一列，那是契约变更，未做。

**三、融合用 RRF（倒数排名融合），不是加权。** 余弦相似度与图谱命中数不同量纲，
任何系数都只在这个文件里有意义。RRF 只用排序，任一侧改打分自动适配。

### 测试增长

649 → 709（+60）。新增文件：
`test_engine_contract.py`（10）、`test_engine_router.py`（12）、
`test_engine_adapter_chunk.py`（7）、`test_engine_adapter_extract.py`（6）、
`test_engine_adapter_write.py`（10）、`test_engine_adapter_retrieval.py`（8）、
`test_query_route.py`（7）。旧的 `test_engine_adapter_search.py` 随其钉住的
LightRAG 模式映射一起删除。

## 10. 待定

- **agent 服务框架**：用户选定后告知。本设计不依赖它——接口是同步的，任何框架都能调；
  function call 只包检索两个接口，由 agent 服务自己实现。
- **`capabilities`**（§3.7）：已确认接受。
- **交付分批**：已确认先交付契约 + 注册表 + 路由器（第 2、3 步，不碰 LightRAG），
  LightRAG 适配器（第 4 步）待 §9 第 1 步的探查结论。
