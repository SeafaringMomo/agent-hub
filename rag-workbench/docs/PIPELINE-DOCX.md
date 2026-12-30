# docx 数据链路：从原文到切片、问答对、向量与知识图谱

本文以 `.docx` 为例，逐段说明一个文档在这个工作台里经过的每一步：解析成文本、
切成片、生成问答对、向量化并写入 Milvus，以及抽取实体关系并写入 Neo4j。文中所有路径
都是仓库内的真实实现（五包结构：`rag_core` / `rag_storage` / `rag_split` /
`rag_ingest` / `rag_workbench`），行号以当前分支为准。

> 先说明一个容易误解的前提：**索引的写入与读取都经 `rag_storage` 的存储端口，
> 不在引擎内部直接连库**。索引侧是一个可替换的引擎契约（`rag_core/engine_api.py`：
> `chunk` / `extract_graph` / `write_vectors` / `write_graph` / `search_vectors` /
> `search_hybrid`），**LightRAG 是当前唯一注册的适配器**，它只提供 token 切分与实体
> 抽取；切片向量、实体与关系的写入，以及检索，都由适配器经存储端口完成。工作台自己那
> 套字符切片 + `MILVUS_COLLECTION` 的“原生引擎”已删除（`char_chunk` 策略、
> `rag_ingest/embedding.py` 与检索分支一起下线）。`ingest-model` 组的 `engine` 仍然
> 存在，但只注册了 `lightrag` 一个适配器，旧的 `native` 会被
> `rag_core/engines.normalize_engine()` 映射到 `lightrag`，不会被拒绝。切分页
> （`rag_split`，:8101 的 `/v1/*`）产出的切片就是 LightRAG 的 **token** 切片，入库时
> 原样写入索引，与下载件一一对应。

```
                      ┌──────────────────────────────────────────────┐
 .docx ──upload──▶    │ POST /v1/jobs           (rag_split, :8101)    │
                      │   临时文件 → job 行 → split_pool             │
                      └───────────────┬──────────────────────────────┘
                                      ▼
                      ┌──────────────────────────────────────────────┐
                      │ rag_split/split.py  split_document           │
                      │  1 save_source        source.docx            │
                      │  2 parse_document     MinerU / MarkItDown    │
                      │  3 document_text()    markdown               │
                      │  4 chunk_document()   LightRAG token chunker │
                      │  5 save_chunkset      chunks.jsonl/.md/...    │
                      │  6 qa.generate         qa/qa.jsonl (可选)    │
                      └───────────────┬──────────────────────────────┘
                                      ▼   data/staging/<doc_id>/
                      ┌──────────────────────────────────────────────┐
                      │ POST /v1/jobs           (rag_ingest, :8102)   │
                      │  profile = full / archive                    │
                      └───────┬───────────────────────┬──────────────┘
                              ▼                       ▼
                   MinIO                  LightRAG 适配器（引擎契约）
                   documents/…            ├─ 向量端口 → Milvus
                   chunksets/…            └─ 图谱: Neo4j 标签的节点与边
```

切分与入库分属两个进程：切分只写本地暂存与 `data/split.sqlite3`，不碰任何对象
存储；入库进程读暂存、写 MinIO / Milvus / Neo4j，并记 `data/ingest.sqlite3`。
中台（`rag_workbench`，:1579）不持有引擎，`/api/chat`、`/api/graph/*` 都是对
`rag_ingest` 的 `/v1` 转发。

---

## 1. 上传：一个文件变成一个 job

入口是 `rag_split` 的 `POST /v1/jobs`（`rag_split/routes.py`）：

1. 扩展名必须在 `ALLOWED_EXTENSIONS` 里，`.docx` 在其中。
2. 大小上限 `MAX_UPLOAD_MB=100`，超限直接 `413`。
3. 参数先校验，随后立刻写进本进程的账本 `data/split.sqlite3`：`jobs`
   （kind=`split`）、`job_items`（doc_id + 文件名）、`update_job(status="running")`。
4. 请求体落到 `settings.upload_dir` 下的临时文件，因为 `BackgroundTasks` 在响应
   返回后才执行，临时文件必须活到那时。
5. 响应只回 `{job_id, document_id, filename, chunker}`，前端据此轮询
   `GET /v1/jobs/{job_id}`。

`run_split_job`（`rag_split/jobs.py`）把实际工作提交到 `split_pool`
（`max_workers = CONVERSION_WORKERS`，默认 2）。选择线程池而不是直接
`BackgroundTasks`，是因为解析和模型调用都很慢，不该占住请求线程；池大小同时限制
了对 MinerU 和模型服务的并发。

**这一步不碰任何数据库和对象存储**——这是刻意的：切分页在 Milvus / Neo4j /
MinIO 全部宕机时仍然可用（`rag_split/split.py` 模块文档）。唯一的写是本进程的
`split.sqlite3`。

---

## 2. 解析：docx → 统一文档

`split_document`（`rag_split/split.py:60`）先调用
`staging.save_source(doc_id, filename, raw)`（`rag_core/shared/staging.py:100`），
把原件存成 `data/staging/<doc_id>/source.docx`。

然后 `parse_document`（`rag_core/parsing/convert.py:25`）按固定顺序路由：

| 顺序 | 条件 | 转换器 |
|---|---|---|
| 1 | 扩展名属于纯文本集合（`.txt/.md/.markdown/.csv/.json/.log`）且未强制 MinerU | 本地解码（`document_parser.parse_text_file`） |
| 2 | 配置了 `MINERU_URL` 且扩展名在 `MINERU_EXTENSIONS ∩ MINERU_NATIVE_EXTENSIONS` 里；或页面勾选了“使用 MinerU”且扩展名在 MinerU 支持范围内 | MinerU（`mineru_client.parse_with_mineru`） |
| 3 | MinerU 失败且 `MINERU_FALLBACK_TO_MARKITDOWN=true` | MarkItDown |
| 4 | MarkItDown 也失败、且是纯文本扩展名 | 本地解码兜底 |

`.docx` 不在纯文本集合里，但在 `MINERU_NATIVE_EXTENSIONS`
（`rag_core/parsing/mineru_client.py`）之中；本机 `.env` 已配置 `MINERU_URL` 且
`MINERU_EXTENSIONS` 含 `.docx`，所以默认路径就是 **MinerU**。MinerU 不可达时自动
降级为 MarkItDown，结果里的 `source.converter` 记录真正用了哪一个，界面据此显示
“已通过 mineru 解析”或“本地解析”。

MinerU 客户端（`rag_core/parsing/mineru_client.py`）在 `MINERU_ASYNC=true` 时走
`POST /tasks` + 轮询，而不是长期占住一个 HTTP 连接；轮询期间通过
`progress(...)` 把队列位置报给 `job_steps`。

### 统一文档 schema

所有转换器产出同一结构（`rag_core/parsing/document_parser.py` 模块文档）：

```json
{
  "schema": "rag.document",
  "schema_version": "1.0",
  "source":   {"filename", "ext", "sha256", "bytes", "converter", "converter_version", "parsed_at"},
  "metadata": {"page_count", "block_count", "char_count", "image_count"},
  "pages":    [{"page_idx": 0, "blocks": [{"type": "text|title|table|image|equation|list|code", "text": "...", "level": 1, "bbox": [...]}]}],
  "images":   [{"name", "object_key" | "data_uri"}],
  "markdown": "..."
}
```

- `markdown` 是**唯一**喂给切分器的文本（`document_parser.document_text:125`）。
- `pages/blocks` 保留版面，用于事后恢复页码和章节标题（引用要用）。
- MinerU 的原始产物：页面勾选“使用 MinerU”且实际由 MinerU 解析时，
  `_capture_mineru`（`rag_split/split.py`）把 MinerU 自己返回的材料存到
  `data/staging/<doc_id>/parse/`，可下载，但**从不作为索引输入**。产物是
  `markdown.md`、`content_list.json`、`middle.json`、`model_output.json`，以及
  `images/`。后两者是 MinerU 版面/模型 JSON，请求时由
  `return_middle_json` / `return_model_output` 索取，只为让下载件与该服务自带 UI
  的导出可比；某个 MinerU 版本不返回它们时，对应的文件不写入，下载仍正常。

解析成功后 `job_steps` 记一行 `parse=completed`，消息里带字符数。

---

## 3. 文本 → 切片

### 3.1 入口与归一化

`split_document` 取 `document_text(document)`，空文本直接失败
（`rag_split/split.py:60` 起）。

**固定切分前有一次归一化**：`chunk_document` 走 LightRAG 路径时先对文本调用
`chunking.lightrag_text(text)`（`rag_core/chunkers/token.py:63`），即 LightRAG
自己的 `strip_control_characters` 再加 `strip()`，然后才交给 token 切分器。

**为什么要归一化**：LightRAG 自己的切分器对输入会做同样的清洗，工作台若用未清洗的文本
切分，切片边界就会和 LightRAG 原生切分的结果错位。入库虽然把暂存切片原样写入（不再重
切），归一化仍保留，因为切分页的切片也用于与 LightRAG 导出件对照。

**AI 切分不做这层归一化**：`ai_chunking.split_semantic`（`rag_split/ai_chunking.py`）
直接在 `document_text(document)` 的原文上定位字符偏移，切片是原文子串。落盘的
`text.txt` 仍然写归一化后的文本（`stored_text = chunking.lightrag_text(text)`），
所以对含控制字符的文档，AI 切片的 offset 与 `text.txt` 可能差几个字符；`chunks.jsonl`
里的正文本身不受影响，入库时按原样整片写入索引。

### 3.2 两种切分器

| 切分器 | 单位 | 实现 | 用于 |
|---|---|---|---|
| 固定切分 `fixed` | **token** | LightRAG `chunking_by_fixed_token` + `TiktokenTokenizer`（`rag_core/chunkers/token.py`） | 切分页默认 |
| AI 语义切分 `ai` | 字符（上限） | `rag_split/ai_chunking.py` | 切分页可选 |

切分页调用的是 `chunk_document("lightrag", document, size, overlap, method=...)`
（`rag_core/chunkers/document.py:22`），所以即使选“固定切分”，用的也是 LightRAG
的 token 切分器。工作台的字符切分器（`rag_core/chunkers/char.py`）只剩
`content_hash` 和一个没有任何引擎会选中的分派分支，不参与这条链路。默认
`size=1200`、`overlap=100`（`LIGHTRAG_CHUNK_TOKEN_SIZE` / `LIGHTRAG_CHUNK_OVERLAP_SIZE`）。

`validate_limits`（`rag_split/split.py:40`）在读取文件前就拒绝非法值：token 切分
的下限是 LightRAG 硬性要求的 **64**，上限 20000，且 `overlap < size`。

AI 切分的机制值得单独说，因为它决定了“模型永远进不了索引”：

1. 按段落对齐切出**窗口**（`ai_chunking.make_windows`，默认 3000 字符，
   窗口间重叠一个段落），窗口只是给模型看的上下文，不是切片。
2. 模型返回若干 **anchor**——prompt 要求给出新段落开头的连续 12–20 个字符，必须是
   原文逐字片段；服务端接受 8–80 字符（`MIN_ANCHOR_CHARS` / `MAX_ANCHOR_CHARS`），
   过短无法唯一定位，过长容易跨窗口。
3. 服务端用 `str.find` 在原文里定位 anchor，换算成绝对偏移；找不到的 anchor
   被丢弃并计入 `manifest.dropped_anchors`，**绝不猜位置**。
4. 切片体始终是原文的子串，因此模型幻觉不可能进入索引。
5. 整个窗口失败时，只有在 `AI_CHUNK_FALLBACK_FIXED=true` 时才回退固定切分，
   并在 `manifest.fallback` 里记录。
6. 切开后再做一次收尾：短于 `AI_CHUNK_MIN_CHARS`（默认 200 字符）的切片并入
   相邻切片，只要合并后不超过 `AI_CHUNK_MAX_CHARS`（默认 1500）——否则一个小标题
   会单独成为一片。

### 3.3 `Chunk` 结构

```python
@dataclass(frozen=True)
class Chunk:          # rag_core/shared/chunks.py:20
    index: int
    content: str
    tokens: int | None
    page: int | None
    section: str | None
    start: int | None
    end: int | None
    # 写入时由 staging.name_chunks() 补上，切分器产片时为 None
    chunk_id: str | None = None        # 序列化为 `id`：<full_doc_id>-chunk-<index, 3 位>
    order_index: int | None = None     # 序列化为 `chunk_order_index`（LightRAG 的字段名）
    file_path: str | None = None       # 序列化为 `file_path`：原始文件名
    full_doc_id: str | None = None     # 序列化为 `full_doc_id`：文档 id
```

`page` / `section` 由 `document_parser.chunk_provenance(document, contents)`
（`rag_core/parsing/document_parser.py`）恢复：把每个切片在扁平文本里定位，看它
起点落在哪个 page 的区间，并取它之前最近的 `title` block 作为章节。没有页码信息
的解析器给出 `None`，引用就只显示章节或纯文本。

### 3.4 暂存布局

`staging.save_chunkset`（`rag_core/shared/staging.py:146`）写四件套：

```
data/staging/<doc_id>/
    source.docx       原件（下载包会带上）
    chunks.jsonl      程序用：每行一个 Chunk.as_dict()
    chunks.md         人读用：每片前一行 HTML 注释标记边界
    text.txt          切分器实际消费的文本（归一化后）
    manifest.json     切分器、单位、上限、片数、token 总数、模型、解析器
    qa/               问答对（可选，见下一节）
    parse/            MinerU 原始产物（可选）
```

`chunks.jsonl` 每行的字段（`Chunk.as_dict()`，`rag_core/shared/chunks.py`）：

| 字段 | 含义 |
|---|---|
| `index` | 片序号，0 起 |
| `content` | 片正文 |
| `tokens` | token 数（字符切分下为 `null`） |
| `page` / `section` | 溯源：页码与章节标题 |
| `id` | `<full_doc_id>-chunk-<index，3 位>`，与 LightRAG 自己的切片命名同形 |
| `chunk_order_index` | 与 `index` 相同的顺序号，用 LightRAG 的字段名 |
| `file_path` | 原始文件名，引用时要显示的那个 |
| `full_doc_id` | 文档 id；图谱里的 `source_id` 指向它 |

后四个由 `staging.name_chunks()` 在**写入时**补上——切分器产片时还不知道文档 id
和文件名。与 LightRAG 导出对齐的意义在于：下载件能直接与该工具的输出对照，引用里
的切片 id 两边都解析得到。

`manifest.json` 的关键字段（`staging.build_manifest:119`）：

| 字段 | 含义 |
|---|---|
| `engine` | 固定为 `lightrag`（切分页只产 token 切片） |
| `chunker` | `fixed` 或 `llm_semantic`（写实际生产者，不是界面模式） |
| `chunk_unit` | `token` |
| `chunk_size` / `chunk_overlap` | token 数 |
| `chunk_count` / `chars` / `tokens` | 统计 |
| `embedding_model` | 生成向量时用的模型 |
| `parse_engine` | `mineru` 或 `local` |
| `llm_calls` / `dropped_anchors` / `fallback` | 仅 AI 切分 |

`chunks.md` 用 HTML 注释而不是标题分隔，这样切片正文里自带 Markdown 标题也不会
干扰解析（`rag_core/shared/chunks.py:46` `render_markdown`）。

最后更新本进程 `data/split.sqlite3` 的 `documents` 行：`status='chunked'`、
`chunks=片数`、`chunker`、`parse_engine`、`engine='lightrag'`、`qa_pairs`
（`rag_split/split.py` 内）。

---

## 4. 切片 → 问答对

问答对是**可选的独立产物**，由 `qa.generate_for_document`
（`rag_split/qa.py`）生成，写 `data/staging/<doc_id>/qa/qa.jsonl`。

### 4.1 一次模型调用换一片

每片一次 `registry.chat(..., task="qa", response_format={"type":"json_object"})`
调用，prompt 见 `rag_split/qa.py`：

- system：只依据给定切片、问题必须能仅凭该切片回答、答案要具体、问题不重复、
  只输出 JSON。
- user：`文本切片（第 N 片，章节）+ 原文 + 生成至多 K 对`，要求输出
  `{"pairs":[{"question":...,"answer":...}]}`。

并发度 `QA_WORKERS`（默认 3）；单片失败只记录该片索引，不中断整批
（`run.failed_chunks`），因为问答对是附加物，不该毁掉一份可用的切片集。

### 4.2 数量与质量的约束

| 约束 | 值 | 原因 |
|---|---|---|
| 每片上限 | `QA_PAIRS_PER_CHUNK=3`，硬上限 `QA_MAX_PAIRS_PER_CHUNK=10` | 请求越界在路由层 `422` |
| 短切片降额 | 正文 < 200 字符只问 1 对 | 强行要 3 对只会逼模型编造 |
| 问题长度 | 4–300 字符 | 中文“第一个问题？”6 字即成立 |
| 答案长度 | ≥ 8 字符 | 过滤空壳答案 |
| 拒答前缀 | “无法回答/资料不足/未提及/…” | 这些是拒答，不是答案 |
| 去重 | `normalise_question` 去空白、标点、大小写后比较 | 相邻切片常生成同一问题 |

解析器会依次尝试 `json.loads` → 修复后的 JSON → 截取第一个 JSON 对象，全部失败
则返回空列表，而不是抛异常（`qa.parse_pairs`）。

### 4.3 落盘格式

```jsonl
{"id":"<doc_id>-<chunk_index>-<n>","doc_id":"…","filename":"…","chunk_index":0,
 "page":0,"section":"报销制度","question":"…","answer":"…","model":"…","created_at":"…"}
```

`<n>` 是该文档已生成问答对的流水号（`len(run.pairs)`），不是片内序号；同一片
生成两对时两行的 `id` 不同、`chunk_index` 相同（`rag_split/qa.py`）。

同目录 `qa/manifest.json` 记录模型、每片上限、对数、调用数、失败切片，以及
`status`（`ok` / `failed` / `empty`）。
下载走 `rag_split` 的 `GET /v1/documents/{doc_id}/qa.zip`：有问答对时包含
`qa.jsonl`（程序用）、`qa.csv`（人工复核）、`manifest.json`（溯源）；一对都没有时
只带 `manifest.json` 和一份说明原因的 `README.txt`。

**没有问答对时不写 `qa.jsonl`。** 一次调用都没成功、或模型把每一对都写成拒答，
结果是 0 对——此时既不创建 `qa.jsonl`，也删掉上一轮遗留的那份（否则 manifest 的
`pairs: 0` 会和它旁边有内容的文件自相矛盾）。这样的下载只带 `manifest.json` 和一份
`README.txt`，说明是"调用失败"还是"回答被拒"，免得用户拿到一个空文件以为导出坏了。

> **诚实说明**：问答对目前**不参与检索**。它们不会被写进 Milvus，也不会进
> LightRAG。它们是评估/微调用的导出物，检索用的是下面两节的切片、向量与图谱。

---

## 5. 向量化与写入 Milvus

向量化只有一条路：**适配器按切片嵌入、经存储端口写库**。旧的"原生引擎"（工作台
`registry.embed` → `insert_chunks` → 存储端口 → `MILVUS_COLLECTION`）已随 `char_chunk`
策略一起删除；而现在这条路径也改用同一套存储端口，所以下面没有第二条线可对照。

`LightRAGGraphStrategy.index`（`rag_ingest/strategies/lightrag_graph.py`）不再调
LightRAG 自己的 `ainsert`。它把切分服务产出的切片包成契约里的 `Document` + `Slice`，
交给 `LightRAGEngineAdapter`：

1. `adapter.write_vectors(document, slices)` —— 经 `rag_core.model_registry.embed`
   嵌入（`embedding_model` 取自 manifest 的 `embedding_model`，缺省回落 `.env` 的
   `EMBEDDING_MODEL`），再经向量端口
   `vectors.upsert(collection, doc_id, rows, replace=True)` 写入。`replace=True` 是
   必须的：同一文档写第二次不能把行翻倍，较短的改写也要清掉尾部陈旧行。
2. `adapter.extract_graph(document, slices)`（`skip_kg` 时不执行）—— 见 §6。
3. `adapter.write_graph(document, extraction)` —— 经图谱端口写节点与边。

集合名由适配器经 `rag_core/engines.py:lightrag_collection` 拼：
`<workspace>_chunks_<model>_<dim>d`，embedding 模型取自本服务自己的 `ingest-model`，
与查询侧解析出的是同一个名字。本机实际值（`LIGHTRAG_WORKSPACE=lightrag`、`bge-m3`、
1024 维）：`lightrag_chunks_bge_m3_1024d`。

> **索引里只有切片集合。** 契约的 `write_vectors` 写的是切片的向量，检索也读它；
> 实体与关系经 `write_graph` 写进 Neo4j（§6），**不再另建 `entities` /
> `relationships` 两个 Milvus 集合**。`rag_core/engines.py:lightrag_collection` 仍能
> 拼出 `entities` / `relationships` 的名字（`/v1/targets` 会展示），但此版本只有切片
> 集合被写入与读取。

向量端口写出的行（`rag_storage/ports/vectors.py:VectorRow`）带 `content`、`vector`、
`page`、`section`、`title`、`doc_name`、`embedding_model` 与 `metadata`；两后端的
列一致，切换 `STORAGE_BACKEND` 不会悄悄丢字段。行 id 由端口派生：`<doc_id>-<index>`
（`rag_storage/adapters/direct/vectors.py:_row`）。

**索引内容与下载件一致**：入库不再让 LightRAG 重新切分文本，而是把暂存里的切片**原样**
写入，所以下载的 `chunks.jsonl` 与索引里的行一一对应。这正是把写入从 LightRAG 的
`ainsert` 挪到适配器的收益之一——`ainsert` 用的是 `<doc_id>-chunk-<NNN>` 这套 id，
而检索读的端口是 `<doc_id>-<index>`，两套并存会让"读不到"看起来像"空索引"。
`tests/ingest/test_ingest_through_adapter.py` 用一条端到端断言钉住这一点：经策略写入、
经适配器读出，必须能检索回来。

> **为什么界面上没有 `engine` 选择器**：当前只注册了 LightRAG 一个适配器，选择器没有
> 可选项。`ingest-model` 组的 `engine` 键仍在，会校验并记录到任务与文档行，但每个合法值
> （`lightrag`，或遗留的 `native`）都解析成 `lightrag`；接入新引擎等于写一个新的适配器
> 包并调用一次 `register()`。决定写哪几套存储的是入库页的三个目标开关（见 §7）。

---

## 6. 抽取：切片 → 实体、关系 → Neo4j

### 6.1 抽取：逐片一次或多轮 LLM 调用（不写任何库）

抽取是适配器的 `extract_graph`，实现落在
`rag_ingest/engines/lightrag/extraction.py`。它调用 LightRAG 的
`_process_extract_entities`（实例方法，内部取齐 `global_config`、LLM 缓存与 chunk
存储），对**每个切片**抽一次实体与关系（`MAX_GLEANING` 默认 1，即最多一轮补充抽取），
**只返回候选集，不写图谱也不写向量**。保持这一步纯粹是契约的设计：调用方可以抽取一次、
写两处，或只重建向量而不重付一次 LLM 费用。抽取用的是工作台的聊天模型，经
`rag_ingest/lightrag/bridge.py:make_llm_func` 包装，`task="lightrag"`，会计入用量账本。

**切片必须先登记进 LightRAG 的 `text_chunks`。** `_process_extract_entities` 按切片
记录 LLM 缓存引用；不在其中的切片会得到
`Skipping LLM cache write ... will be recomputed on the next run`——读起来像警告，账单
上却是每次抽取都为同一段文字再付一次模型费。所以 `extraction.extract` 先把切片按
LightRAG 自己的 id（`<doc_id>-chunk-<NNN>`）写入 `rag.text_chunks`，再抽取。这是对
LightRAG 内部 KV 的副作用、不是对索引的写入，契约的「纯」说的是图谱与向量，二者在这里
都不被触碰。

模型被要求输出 JSON（`LightRAG/lightrag/prompt.py`）：

```json
{
  "entities": [
    {"name": "住宿费", "type": "费用科目", "description": "出差住宿可报销的费用"}
  ],
  "relationships": [
    {"source": "住宿费", "target": "一线城市", "keywords": "上限,标准",
     "description": "一线城市住宿费每晚不超过 600 元"}
  ]
}
```

限制：单次响应最多 100 条记录、40 个实体（`DEFAULT_MAX_EXTRACTION_RECORDS` /
`DEFAULT_MAX_EXTRACTION_ENTITIES`），超出会被截断；`skip_kg=True`（入库时只勾
Milvus）会跳过整个抽取与写图谱阶段。

返回的 `[(entities_by_chunk, relations_by_chunk), ...]` 被摊平成契约的
`GraphExtraction(entities, relations)`：实体以名字为 id（两次提到 `高压缸` 落到一个
节点，而不是按提及次数分裂），重复项在出口处折叠。

### 6.2 写入图谱：经图谱端口写 Neo4j

写入是适配器的 `write_graph`（`rag_ingest/engines/lightrag/writing.py`），经
`rag_storage` 的图谱端口，而不是 LightRAG 的 `neo4j_impl`。两次调用，而不是一次：
存储端可能接受其一而不接受另一个，且关系依赖两端节点都存在。节点与边都带
`source_id = <doc_id>`，这样删除该文档时能找到它贡献的部分。

节点（`GraphNode`）：

```python
GraphNode(entity_id=…, entity_type=…, description=…,
          source_id=doc_id, file_path=原始文件名)
```

边（`GraphEdge`）：`source`、`target`、`description`、`weight`，外加
`source_id` 与 `extra={"file_path": …}`。

写入（`rag_storage/adapters/direct/graphs.py`；`store` 后端则发往 rag-store `/v1/graph`）：

```cypher
MERGE (n:`<workspace>` {entity_id: row.entity_id})
SET n += row.properties
```

- 标签就是工作区名（`LIGHTRAG_WORKSPACE=lightrag`；空则 `base`），因此图谱与其它系统
  隔离。
- 实体标签名做了反引号转义（`` ` `` 双写），防止工作区名注入 Cypher；其余值一律走参数
  绑定。
- 同一实体在多个切片出现时，抽取阶段已按名字折叠；`source_id` 记的是写它的文档。

关系：

```cypher
MATCH (source:`<workspace>` {entity_id: row.source})
MATCH (target:`<workspace>` {entity_id: row.target})
MERGE (source)-[r:DIRECTED]-(target)
SET r += row.properties
```

**`MERGE` 是无向写法**：A→B 与 B→A 是同一条边，避免重复边。端口层在写入前把两端规范化
成同一顺序（`canonical_pair`），所以从任一侧再写一次都是更新那一条边，而不是建出镜像。
边属性：`description`、`keywords`、`weight`（默认 1.0）、`source_id`、`file_path`。

Neo4j 数据库由 `NEO4J_DATABASE` 决定（本机 `neo4j`）。读取（图谱页）同样走图谱端口，
见 §6.4，所以读写是同一条路径、同一套节点 id。

### 6.3 本地 KV：只剩抽取在用

- **doc_status**：`JsonDocStatusStorage`，落在引擎工作目录下再按 LightRAG 的 workspace
  分一层：
  `data/lightrag/<milvus_db>/<neo4j_db>/<pool_workspace>/<lightrag_workspace>/kv_store_doc_status.json`。
  前三级来自池键（`engine_cache.dir_name()`，空值写 `default`/`base`），最后一级来自
  `LIGHTRAG_WORKSPACE`（本机即 `lightrag`），所以实机路径形如
  `data/lightrag/apptest_database/neo4j/lightrag/lightrag/kv_store_doc_status.json`。
  它记录每个文档处理到哪一步（`pending/processing/processed/failed`），不是 Milvus
  也不是 Neo4j，而是本地 JSON。索引写入已不经过这条流水线，因此它主要服务于抽取时的
  `text_chunks` 登记。
- **KV 文件**：全文、切片、实体、关系、LLM 缓存同样落在该目录
  （`kv_store_*.json`、`kv_store_llm_response_cache.json`）。工作目录按
  `(milvus_database, neo4j_database, workspace)` 分目录（`_dir_name` `/`→`_`），
  **不含 profile 与模型对**：LightRAG 只允许一个实例打开同一命名空间的同一份文件，所以
  同一命名空间下 profile 或模型不同的引擎共用一个目录，而不同命名空间绝不共用。抽取
  （`extraction._engine()`）因此必须走引擎池里的同一个实例，不能另建一个。

### 6.4 读回图谱、以及检索

**图谱页**的读取**不走引擎**，走存储端口。中台的 `/api/graph/*` 是 HTTP 转发，落到
`rag_ingest` 的 `/v1/graph/*`（`rag_ingest/routes.py`），后者经 `_graph_port()` →
`runtime().graphs()` 拿到 `GraphPort`；`STORAGE_BACKEND=store` 时它就是 rag-store 的
`/v1/graph` 适配器，`direct` 时是 Neo4j SDK 适配器，两者回答同一种画布形状：

| 中台转发（`/api/graph/…`） | `rag_ingest` 的 `/v1/graph/…` | 底层（`GraphPort`） | 用途 |
|---|---|---|---|
| `POST /api/graph/labels/popular` | `/v1/graph/labels/popular` | `popular(limit)` | 按度排序的实体名 |
| `POST /api/graph/labels/search` | `/v1/graph/labels/search` | `search(query, limit)` | 模糊找实体 |
| `POST /api/graph/subgraph` | `/v1/graph/subgraph` | `subgraph()` / `whole_graph()` | 子图，`*` 表示全图 |
| `GET /api/graph/workspaces` | `/v1/graph/workspaces` | `workspaces()`（或直连时的 Neo4j 标签扫描） | 命名空间选择器的选项 |

返回前统一归一化成 `{nodes:[{id,label,type,properties}], edges:[{id,source,target,
description,keywords,weight}], truncated}`，前端不依赖 LightRAG 的内部对象。

选择 `workspace` 时端口返回的是一个**副本**（`with_workspace()`），不是就地重绑：
运行时只持有一个适配器，两个并发请求可能指定不同命名空间。`whole_graph()` 之所以存在，
是因为存储网关刻意不提供无界的子图，所以「全图」是分页读取节点与边后拼出来的。

方向上是统一的：**写入**与**读取**都经 `rag_storage` 的存储端口，`STORAGE_BACKEND=store`
时即网关，`direct` 时即 SDK。索引写入（§5、§6.2）与图谱页 / 工作区列表（本节）用的是
同一套端口，所以不存在“同一个 Neo4j、两套客户端”的旧问题。工作区选择器仍然存在，是因为
端口本身按 workspace 绑定（`with_workspace()` 返回副本），页面可以看别的命名空间。

### 6.5 检索与回答

`/v1/query`（`rag_ingest/routes.py:_answer_query`）不再调 LightRAG 的
`answer_with_sources`——那个方法读 LightRAG 自己的 KV，而端口层写入已不再填充它。现在：

1. `_engines()` 经 `EngineRouter` 按 `QueryRequest.engine`（缺省 `lightrag`）取适配器；
2. 适配器 `search_hybrid` 按 `RetrievalMode` 检索，返回 `Hit` 列表——向量模式嵌入问题、
   取最近切片；图谱模式用图谱匹配到的实体名放宽查询再走向量；混合模式两路都跑、按倒数
   排名融合；
3. `rag_ingest` 自己拼提示词、调 `rag_core.model_registry.chat` 生成答案。

契约刻意没有「生成答案」这个方法：把切片变成散文是所有引擎的命中都同样喂养的编排，留在
服务层才能让换引擎不动答案路径。检索为空时直接回「知识库中还没有可用的相关内容」而
**不调用模型**。

**两处已知降级，如实写出：** 其一，图谱模式**弱于** LightRAG 的 `local`——`local` 沿
「实体→切片」链接走，而端口的 `VectorRow` 没有这个字段，所以这里只能用实体名放宽查询；
补上需给 `VectorRow` 加一列，属于契约变更。其二，答案提示词是本服务自己的，措辞可能与
LightRAG 的 `mix` 不同。旧拼写 `mix` / `local` / `global` / `hybrid` / `naive` 仍被映射
到三种中性模式（`local`、`global` 都落到图谱），其它值返回 422。

---

## 7. 入库编排：三个开关变成两种 profile

`rag_ingest/ingest.py` 把 MinIO / Milvus / Neo4j 三个勾选映射成 profile：

| 勾选 | profile | 向量库 | 图库 | 可检索 |
|---|---|---|---|---|
| Milvus + Neo4j（MinIO 可选） | `full` | Milvus | Neo4j | 是 |
| 只勾 Milvus | `full`（附警告） | Milvus | 也写 Neo4j | 是 |
| 只勾 Neo4j | `full`（附警告） | 也写 Milvus | Neo4j | 是 |
| 只选 MinIO | `archive` | — | — | 否 |

`plan()`（`rag_ingest/ingest.py`）只有两种结果：勾了 `milvus` 或 `neo4j` 就是 `full`
（引擎契约的一次完整写入：向量 + 图谱），两个都没勾而勾了 MinIO 就是 `archive`。MinIO
另决定原件与切片包是否归档。

> **为什么没有 `vectors` / `graph` 两个 profile**：一次 `extract_graph` 同时产出实体
> 与关系，`write_vectors` 与 `write_graph` 是两个接口，但入库不把它们拆成两个独立任务
> ——现成的切分只会被抽取一次，拆成两条路径意味着重复抽取或重复计费。所以只勾一侧时，
> `plan()` 给出警告，说明另一侧也会被写入，而不是承诺一件不会发生的事。要真的只重建向量
> 或只重建图谱，是调用契约的两个 `write_*` 各自跑一遍，不是这次入库的开关。

`_write_targets`（`rag_ingest/ingest.py`）的顺序：

1. `_archive`：原件 → `documents/<doc_id>/<原文件名>`；四件套 →
   `chunksets/<doc_id>/…`，全部写入 LightRAG 的 bucket（`apptest-bucket-lightrag`，
   见 `rag_core/engines.py:lightrag_bucket`；写前会确保 bucket 存在）。未选 MinIO
   时这一步记 `minio=skipped`。
2. 策略以 `minio` → `lightrag` 的顺序上报进度：这两个步骤先被标成 `processing`
   （`minio` 由 `_archive` 自己置位、完成时置 `completed`；`lightrag` 由策略的
   `progress` 回调置位），`milvus` / `neo4j` **不会**经过 `processing`。
3. 策略 `LightRAGGraphStrategy.index`（`rag_ingest/strategies/lightrag_graph.py`）把暂存
   切片包成 `Document` + `Slice`，交给 `LightRAGEngineAdapter`：`write_vectors` →
   （`skip_kg` 时不抽取）`extract_graph` → `write_graph`。三个方法都经存储端口，索引里的
   行就是下载件里的切片。
4. 成功：`lightrag` 先置 `completed`，随后按所选目标补记 `milvus` / `neo4j` 两个
   `completed` 步骤（只在本进程确知写了哪边时出现）；`_mark_ready`
   （`rag_ingest/ingest.py`）**upsert** 一行到本进程 `data/ingest.sqlite3` 的
   `documents` 表（`status='ready'`、profile、数据库名、集合名、`embedding_model`）。
   这一行既是去重依据（`/v1/documents` 据此把已写文档从待入库列表里剔除），也是删除
   时定位引擎的依据。
5. 失败：失败记在策略自己的那一步（`lightrag`），文档行与 job item 都置
   `failed`，作业汇总按失败条数给出 `failed`/`partial`。

引擎（抽取用的 LightRAG 实例）是按
`(milvus_database, neo4j_database, workspace, model_pair)` 缓存的 LRU
（`LIGHTRAG_ENGINE_POOL_SIZE=6`，`rag_ingest/strategies/engine_cache.EngineCache`）。
构造 LightRAG 时它会读 `MILVUS_DB_NAME`/`NEO4J_DATABASE`/`*_WORKSPACE` 环境变量，
因此构造过程由全局锁串行化，构造前后保存/恢复环境。
`MILVUS_DATABASE=apptest-database` 这种含连字符的名字会先被清洗成
`apptest_database`（`rag_ingest/ingest.py` 里 `Targets.resolved_*`），否则同一个目标
会产生两个引擎。写入向量与图谱本身不再取决于这个实例，只有抽取要它；检索完全不需要。

---

## 8. 存储对照总表

| 产物 | 位置 | 键 / 集合名 | 读它的代码 |
|---|---|---|---|
| 原件 | MinIO（引擎 bucket） | `documents/<doc_id>/<原文件名>` | `_archive` |
| 切片四件套 | MinIO（引擎 bucket） | `chunksets/<doc_id>/{chunks.jsonl,chunks.md,text.txt,manifest.json}` | `_archive` |
| 本地暂存 | `data/staging/<doc_id>/` | 同上 + `source.docx`、`qa/`、`parse/`、`artifacts.json` | `rag_core/shared/staging.py` |
| 切片向量 | Milvus `<ws>_chunks_<model>_<dim>d` | 适配器 `write_vectors` 经向量端口写；行 id `<doc_id>-<index>` | 适配器 `search_*`（存储端口）/ `/v1/graph/*` 无关 |
| 图谱 | Neo4j `(:lightrag)` 节点、`DIRECTED` 边 | `entity_id`；节点与边带 `source_id=<doc_id>` | `rag_ingest` 的 `/v1/graph/*` 与检索（存储端口） |
| 文档处理状态 | `data/lightrag/<milvus_db>/<neo4j_db>/<pool_ws>/<lightrag_ws>/kv_store_doc_status.json` | 本地 JSON | `engine.document_status` |
| 切分文档行 | `data/split.sqlite3` 的 `documents` | — | `rag_split` |
| 入库文档行 | `data/ingest.sqlite3` 的 `documents` | — | `rag_ingest` |
| 问答对 | `data/staging/<doc_id>/qa/qa.jsonl` | — | `rag_split` 的 `/v1/documents/{id}/qa` |
| 作业进度 | 各进程自己的账本（`split.sqlite3`/`ingest.sqlite3`，中台作业在 `usage.sqlite3`）的 `jobs/job_items/job_steps` | — | 中台 `/api/jobs` 合并三处 |
| 模型用量 | `data/usage.sqlite3` 的 `usage` | — | `/api/usage`（合并三处） |

整个仓库只有一个共享目录：`data/staging/<doc_id>/`。三个进程各写各的账本，
`/api/jobs` 与 `/api/usage` 在中台把三处合并；某个服务没应答时归到
`X-Unavailable-Services` 头，页面显示非阻断提示而不是空页。

---

## 9. 幂等、重复与删除

- **重复上传**：LightRAG 在入队时做两道判重——同一 `file_path`（NFC 归一化后的
  文件名）与同一 `content_hash` 都算重复，命中后记 `duplicate_kind` 并跳过抽取
  （日志 “Duplicate document detected”，`LightRAG/lightrag/pipeline.py`）。
  所以同名不同内容、或不同名同内容都不会重复建立索引；工作台自己不额外去重，
  split 文档行仍是每次上传一条。
- **重复入库**：`rag_ingest` 用两重机制挡住重复——(a) `_in_flight()` 查本进程
  `ingest.sqlite3` 里 `running`/`queued` 的 job item，命中则 `POST /v1/jobs` 返回
  `409`；(b) 写完的文档在 `documents` 里是 `status='ready'`，`/v1/documents` 的待
  入库列表据此把它剔除，所以它不会再出现在可提交清单里。这两层都不能省：LightRAG
  按文档 id 落库，同一次写入重复提交并不会自动去重成一行。
- **重新切分**：切分页删除后重传最干净。**没有** `POST /api/documents/{id}/reindex`
  之类的接口——旧的 reindex 随 D 清单一起删除了。
- **删除顺序**（`rag_ingest` 的 `DELETE /v1/documents/{id}` → `ingest.delete_document`）：
  先从 `ingest.sqlite3` 的 `documents` 行读出 `ingest_profile` / 数据库名，据此让引擎池
  取出**同一个**实例并调用 `adelete_by_doc_id`；再经存储端口删掉该文档在 MinIO 里的原件
  与切片包（`_remove_archived_objects`，按 `documents/<id>/`、`chunksets/<id>/` 前缀
  清）；最后删本地暂存，删 `documents` 行。没有文档行（只暂存、从未写入）时仍清暂存；
  `archive` 文档没有索引可取，只清暂存。任一步失败只记日志、不阻塞——暂存仍然可删，索引
  残留可以靠再次删除或重建清理。
  > **索引清理由 `_remove_indexed_rows` 负责**，因为 `adelete_by_doc_id` 清的是
  > LightRAG 自己那份状态，而索引现在经端口写入。
  >
  > **向量行已清**：`VectorPort.delete_document(collection, doc_id)` 按文档删掉
  > `<doc_id>-<index>` 那一批，集合名与写入时同一处解析。
  >
  > **图谱节点/边未清（已知缺口）**：`GraphPort` 没有「按 `source_id` 列出实体」的查询，
  > 而 `whole_graph()` 是带 limit 的分页——在大图上扫描会中途截断，删不干净却报成功。
  > 所以这里**不删**、只记一条 WARNING 说明原因，节点上的 `source_id` 保留，等端口补上
  > 按来源删除的能力再接（需转交 rag-store 仓库的 `RAG-WORKBENCH-API-FEEDBACK.md`）。
  > 清 MinIO 原件与切片包已生效（与旧文档相反，旧行为是不删）。
- **只勾一侧仍按 `full` 写入**：`/v1/targets` 对 `full` / `archive` 各返回
  `retrievable`（前者真、后者假）；只勾 Milvus 或只勾 Neo4j 时入库页会显示“另一侧也会被
  写入”的警告，实际仍写向量 + 图谱两边（见 §7）。

---

## 10. 一条 docx 的实机验证序列

前提：切分服务 `:8101`、入库服务 `:8102` 都在跑（`AUTO_START_SERVICES=true` 时
由中台拉起），Milvus / MinIO / Neo4j 可达。

```bash
# 1) 切分（打到切分服务 :8101；替换为真实文件名）
curl -s -X POST http://127.0.0.1:8101/v1/jobs \
  -F "file=@报告.docx;type=application/vnd.openxmlformats-officedocument.wordprocessingml.document" \
  -F "chunker=fixed" -F "chunk_size=1200" -F "chunk_overlap=100" -F "qa_pairs=3"

# 2) 轮询作业（切分服务的账本）
curl -s http://127.0.0.1:8101/v1/jobs/<job_id>

# 3) 查看切片与清单（切分服务）
curl -s "http://127.0.0.1:8101/v1/documents/<doc_id>/chunks?limit=5"

# 4) 入库（打到入库服务 :8102；三目标全开 = full；targets 的三个字段都是布尔值）
curl -s -X POST http://127.0.0.1:8102/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"doc_ids":["<doc_id>"],"targets":{"minio":true,"milvus":true,"neo4j":true}}'

# 5) 检索（可走中台的 /api/chat，它转发到入库服务；也可直接打 :8102/v1/query）
curl -s -X POST http://127.0.0.1:1579/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"……","engine":"lightrag"}'

# 6) 看图谱（中台转发到入库服务的 /v1/graph/subgraph）
curl -s -X POST "http://127.0.0.1:1579/api/graph/subgraph?label=*&max_depth=2&max_nodes=50"
```

> 端口：中台默认 `1579`（`PORT`），切分 `8101`，入库 `8102`。旧文档里的 `:8000`
> 与 `/api/split/*`、`/api/ingest/*` 都是旧单体的入口，已删除。

判断成功的标志：

- 切分作业的 `job_steps` 全部 `completed`；入库作业的 `staging`/`minio`/`lightrag`
  步骤全为 `completed`，所选目标对应的 `milvus`/`neo4j` 也是 `completed`，不再有停在
  `processing` 的步骤。
- MinIO 的 LightRAG bucket 里出现 `documents/<id>/<原文件名>` 与
  `chunksets/<id>/` 四件套，且对象名就是中文原名。
- Milvus 的 `lightrag_chunks_bge_m3_1024d` 行数增加；新增行的 id 形如
  `<doc_id>-<index>`（端口派生，不是 LightRAG 的 `<doc_id>-chunk-<NNN>`），这是判断写入
  确实走了端口的一个直接标志。
- Neo4j 出现 `(:lightrag)` 节点与 `DIRECTED` 边，且节点带 `source_id=<doc_id>`。
- `/api/chat` 的 `sources` 里 `doc_name` 是原始文件名。
- `GET :8102/v1/documents` 里该文档消失（它已是 `ready`）。
- 新增 `tests/ingest/test_ingest_through_adapter.py` 应通过：它经策略写入、经适配器检索，
  证明刚入库的文档能被查回来。

---

## 11. 常见误解澄清

1. **“切分页的固定切分 = 字符切分”**：不是。切分页只有 token 切分。工作台的字符
   切分器（`rag_core/chunkers/char.py`）只剩 `content_hash` 与一条没有任何引擎会选中
   的分派分支，不在任何产品链路里。
2. **“有引擎可以选”**：界面上没有选择器，但引擎层是可替换的。当前只注册了 LightRAG
   一个适配器（`ingest-model` 的 `engine` 键唯一合法值是 `lightrag`，旧的 `native` 被
   映射过来）；接入新引擎等于写一个新适配器包并调用一次 `register()`。写哪几套存储由
   入库页的三个目标开关决定（只勾一侧时仍按 `full` 写两侧，见 §7）。
3. **“问答对会被检索”**：不会。它们是导出物，不写任何索引。
4. **“LightRAG 的向量与图谱由它自己直连 Milvus / Neo4j 写入”**：不再是这样。适配器的
   `write_vectors` / `write_graph` 与检索的 `search_*` 都经 `rag_storage` 的存储端口，
   `STORAGE_BACKEND=store` 时即存储网关，`direct` 时即 SDK。LightRAG 只剩 token 切分与
   实体抽取。
5. **“切片下载和索引内容可能不一致”**：入库把暂存里的切片原样写入，不再让 LightRAG
   重切一遍，所以下载件就是索引里的行。
6. **“模型生成的文本可能进索引”**：AI 切分只接受模型给出的、能在原文里找到的
   锚点，切片体永远是原文子串。
7. **“入库会回写中台的文档表”**：不会。各进程各写各的账本，入库行在
   `data/ingest.sqlite3`，切分行在 `data/split.sqlite3`；旧的 best-effort
   `/internal/.../state` 回调已删除。
8. **“删除文档会留下 MinIO 里的原件”**：不会。删除现在会把 `documents/<id>/` 与
   `chunksets/<id>/` 一起清掉（`_remove_archived_objects`）；但见 §9 的已知缺口——索引
   经端口写入后，`adelete_by_doc_id` 清不掉那些向量行与图谱节点，删除可能留下索引残留。
