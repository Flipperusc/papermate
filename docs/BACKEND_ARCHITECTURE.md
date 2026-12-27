# PaperMate 开发与架构

PaperMate 是面向本机或小团队的单机应用。Streamlit 负责交互，独立 worker 处理耗时任务。SQLite 保存权限、工作状态和已发布的文档元数据。PDF、Markdown、图片和检索索引保存在文件系统。网页进程和 worker 必须指向相同的数据目录。

正常启动器加载项目配置。`scripts/run_local.py --preview` 改用 `scripts/isolated_runtime.py` 创建一次性的离线环境，跳过项目配置文件，使用空闲端口。虚构示例由 `src/example_paper.py` 在本机生成，导入经过与用户上传相同的服务、权限检查和任务流程。正常关闭后移除临时目录。

## 一篇论文的生命周期

```mermaid
flowchart TD
    A[在项目内上传 PDF] --> B[校验文件与角色并计算摘要]
    B --> C{同项目已有相同文件}
    C -->|有| D[复用论文并补齐缺失任务]
    C -->|无| E[暂存文件并写入论文记录]
    D --> F[SQLite 任务队列]
    E --> F
    F --> G[解析 PDF]
    G --> H[规范化元素并分块]
    H --> I[事务发布元数据和正文片段]
    I --> J[关键词与向量索引]
    I --> K[原文阅读和私人笔记]
    I --> L[可选翻译和文献卡片]
    J --> M[检索并核验原文]
    M --> N[片段定位或模型问答]
    N --> O[个人问答历史]
    O --> P[用户主动提交反馈]
    P --> Q[团队管理员处理]
```

## 模块边界

| 目录或文件 | 职责 |
| --- | --- |
| `app.py`、`ui/shell.py`、`ui/common.py` | 页面路由、账户、团队、项目、会话版本和公共控件 |
| `ui/workspace.py`、`reader.py`、`document.py`、`inline_figures.py`、`study.py` | 导入、正文、PDF、插图、证据导航和私人研究工具 |
| `ui/library.py`、`cards.py`、`jobs.py`、`management.py` | 目录、筛选、批量操作、任务、反馈和团队管理 |
| `src/application/` | 用户操作对应的用例。上传、排队、提问、翻译和卡片保存的跨模块编排 |
| `src/*_service.py`、`src/card_catalog.py`、`src/card_formats.py` | 角色校验、论文与个人数据访问、任务状态、卡片、反馈和筛选 |
| `src/db.py` | SQLite 连接、事务、初始化、兼容迁移、持久化和读模型 |
| `scripts/worker.py` | 领取、续租、运行、发布和异常分类 |
| `src/pdf_parser.py`、`local_figures.py`、`mineru_client.py`、`chunker.py` | 解析提供方、图文元素、章节、语义和表格分块 |
| `src/retrieval/`、`src/vector_store.py`、`src/rag_pipeline.py` | 查询规划、检索、排序、核验、上下文和问答 |
| `src/files.py`、`document_assets.py`、`backup.py`、`vector_cleanup.py` | 路径约束、按需读取、文件发布、冷备份和向量清理 |

业务层不导入 Streamlit。UI 从授权服务读取展示数据，通过用例提交操作。页面、片段刷新和下载回调都需要验证访问权限。UI 中的隐藏按钮只能帮助用户理解权限，服务仍须拒绝越权操作。新逻辑优先写成可独立测试的函数。

## 数据和并发约定

- `db_session()` 复用当前事务，独立使用时会打开并关闭自己的连接。`transaction()` 用 `BEGIN IMMEDIATE` 串行化短的读改写操作，通过 `ContextVar` 复用嵌套调用。内部服务抛出的异常应向外传播，嵌套调用没有单独的提交边界。
- 数据库启用 WAL、外键和忙等待。禁止在写事务中等待外部服务、模型推理或大文件写入。上传先写临时文件，在事务里重新检查权限与重复项，失败或竞争失败时清理本次创建的文件。
- `init_db()` 对单个进程和数据库路径复用已经成功的初始化。升级前备份。跨进程迁移由数据库锁保护。需要更改旧唯一约束时，先保留主键、已有索引和触发器，检查数据和外键后再完成迁移。遇到无法安全迁移的未知列会回滚。
- 历史数据只有在归属可判定时才能分配。多人环境里没有明确归属的旧论文不会分配给第一个登录者。诊断脚本能提示待核查记录。
- `papers` 与 `chunks` 是已发布版本的依据。重新解析使用独立的 `run-...` 目录，成功后发布新的 Markdown 路径和片段，清除旧译文关联及索引通道。重新解析失败时，原有可读版本继续可用。旧目录可能仍在磁盘上。
- `reader_preferences` 按账户记住已保存的字号、字体、纸色和对齐方式。`reading_state` 以用户和论文为单位。私人标签按用户、论文和规范化名称去重。`reading_tags` 的复合外键确保删除阅读记录时同步删除标签。笔记、标签和阅读阶段使用 `revision` 做并发检查。更新收藏、打开时间或 PDF 书签不会增加笔记版本。草稿只在当前浏览器会话中保存。
- `qa_logs` 保存个人问题和答案。`src/qa_records.py` 将引用节选、排名、来源和检索统计分别写入 `citations_json` 和 `retrieval_json`，过滤本机路径字段、整张表格和外部接口错误。旧记录缺失指标时不重算。提交反馈后才进入团队反馈列表，管理员只能用 `feedback_id` 查询同一团队、论文、项目和提交者的对应证据。新生成的 `bad_cases` 通过 `feedback_id` 与原始反馈关联，同一用户对同一次问答的重复提交复用首条记录。提交者可以查询处理状态，处理备注保留在管理端。旧记录没有可验证的关联时不会按问题文本猜测归属。
- 卡片库默认私有，主动共享后同团队成员可读。下载执行时重查会话版本及角色，卡片导出还会重新检查可见范围。密码更新后旧会话在下一次检查时失效。

## 任务和发布

默认 worker 运行三条并发处理线程，分别负责 `parse`、`index` 和 `translate,card,eval`。单篇论文同时只运行一个任务。`eval` 汇总当前项目的可解析、可检索和缺失正文情况。检索准确率由单独的标注评估脚本测量。

1. 用例验证团队、项目和论文后提交任务。重复点击会复用兼容的活动任务。卡片任务还区分提交者与卡片库。
2. worker 做只读候选检查，再在事务内领取可运行的任务。索引、翻译和卡片需要已发布的解析结果。领取后设置 `worker_id`、尝试次数、心跳和租约有效期。
3. 默认租约为 300 秒，后台定期续租。空闲和任务执行期间都会按进程和任务类型刷新 `worker_presence`。联合启动器会核对本次启动的实例编号，正常退出后各进程只注销自己的心跳。`worker_health.py` 默认检查最近 90 秒的心跳，不创建或迁移数据库。
4. 模型、PDF 解析和索引计算在写事务外进行。BM25 和译文先在目标目录写临时文件并刷新到磁盘。提交前复核执行者、尝试次数、有效期、论文归属与团队角色。在短事务里更新任务及论文，再替换准备好的单个文件。
5. 取消运行中的任务会撤销租约。旧 worker 迟到的结果无法提交。已发出的第三方请求无法保证撤回。失败或取消的重新构建会尽量恢复已发布状态。解析失败还会结束依赖它的等待任务。
6. 临时故障按有限次数和退避时间重试。输入无效、权限变化、缺少必需密钥等会直接失败。默认自动恢复过期租约，耗尽尝试次数后保留失败原因。手动重试开始新的尝试预算。
7. SQLite 事务与文件系统、Chroma 各自有独立的故障边界。断电后应检查数据库、文件与索引的一致性。系统只使用成功发布的检索通道，检索结果还须与当前 SQLite 正文相符。需要时从已发布片段重建索引。

首次收到 SIGTERM 或 Ctrl+C 时，worker 停止继续接单并等待在途任务完成。联合启动器通过专属管道请求后台退出，最多等待 20 秒，Compose 给容器留出 30 秒。强制中止的任务依靠租约恢复。`scripts/worker.py --once` 只领取一次。`--types parse` 等参数可限制任务种类，`--serial` 串行处理全部类型。`--recover-running` 用于确认原 worker 已退出后的人工恢复。

## 解析、阅读和翻译

`PDF_PARSE_PROVIDER=auto` 根据 MinerU 凭据选择提供方。`PAPERMATE_OFFLINE=true` 强制本地解析并停用外部模型客户端。

本地解析保留段落和物理页号，写出带页标记的 Markdown。可选插图从正文页的可见位图中提取，按资源去重，每篇最多 48 张、64 MiB。图像内的文本、扫描识别和矢量图保真需结合 PDF 或有授权的解析服务。MinerU 路径会规范化正文、表格、公式和图片信息，并在配置允许时调用视觉模型。

阅读器按需渲染单个 PDF 页面。原文标记通过归一化文字和偏移映射定位到片段，无法精确匹配时用邻近位置并显示提示。Markdown 和数学公式转成 HTML 后按允许列表清洗。正文图片从当前论文已登记的本地文件生成有大小限制的预览，外部图片链接不会被自动载入。

翻译将代码、公式和链接等内容转为占位符，检查返回结果中的数量、顺序和非空内容。按内容与模型缓存完整片段。译文独立写入 `.zh.md`，失败时保留已发布的原文与旧译文。双语对照按章节或段落对齐，结构差异会产生提示。

`doctor_backend.py --read-only` 以 `mode=ro` 连接已存在的 SQLite，关闭初始化、自动迁移和运行目录写入探测。`--check-files` 还会调用 `src/library_audit.py`，在不打开向量库的前提下校验文件、已有摘要、关键词索引和数据库。为避免把上传与发布中的变化误判为故障，深度检查宜在暂停写入时进行。

## 跨论文查找

`list_accessible_papers` 为论文库分页，先按团队、项目、个人阅读状态等条件筛选。文件名、论文号、个人笔记和标签与可选正文匹配取并集。只有当前页的可见论文才会额外查询首个匹配片段和前后文。跳转时再次校验访问权限。

`src/library_search.py` 提供可选的 SQLite FTS5 trigram 索引。通过 `scripts/library_search_index.py` 显式开启。索引不另存整段正文，`pm_text_refs` 为每个片段提供稳定整数键，避免数据库整理引起隐式行号变化。三个触发器在片段增删改的同一事务中同步。维护工具核对已有对象定义，建表、回填、校验和启用触发器整体提交或整体回滚。

对长度至少为三个字符的查询，取开头、中间和末尾的三字符组合，转义后仅用于选取候选论文。达到第 513 个候选片段时放弃预筛，按论文直接查找。最终匹配统一使用 `instr(lower(text), lower(?))` 验证，保留标点、引号、百分号、下划线和短词的字面语义。SQLite 默认 `lower` 的大小写转换主要适用于 ASCII。索引缺失时继续提供普通搜索。

## 检索和引用

1. `query_planner.py` 与 `tokenizer.py` 分析中英文、章节意图、术语、实验指标和图表引用。`reading_service.search_evidence` 的原文查找只使用本地关键词索引。
2. `BM25Store` 发布 JSON 快照，使用倒排表、正 IDF、有限缓存和 Top-K 排序。按路径、文件大小、时间和文件身份区分版本。worker 在写入时逐片段保存词频，减少首次搜索时的分词开销。缺少当前词频字段的旧 JSON 可直接加载，缺失部分在内存中重新分词。始终忽略旧 pickle。修改正文分词规则时同步升级 `TF_FIELD`，深度巡检会按当前版本核对检索文本与词频。
3. `VectorStore` 先计算向量，再加跨进程文件锁访问嵌入式 Chroma。写入按批次执行，结束后关闭客户端。删除论文时登记 `pending_vector_deletes`，索引线程重试删除 PaperMate 集合中指定论文的记录。
4. `HybridRetriever` 按发布通道决定是否并行查询。单路故障时保留另一条结果。全部通道失败与检索无匹配是不同状态。`published.checked_hits` 按论文、片段 ID、序号、页码和文字核对来源，淘汰过时内容。
5. RRF 合并多路排名，重排后再展开相邻证据。`context_builder` 依据字符预算保留片段、去重并生成引用编号。没有足够证据时返回证据不足提示。
6. 模型只收到选出的上下文与问题。回答中的编号由 `citation_report` 和系统生成的来源比对。编号检查不能确认某句话由引用支持，人工复核时可从回答跳回原文。
7. LLM、Embedding 和 VLM 使用 `src/external_call.py` 的有限重试。`EXTERNAL_API_MAX_ATTEMPTS` 控制外部调用尝试次数，`EXTERNAL_API_RETRY_BASE_SECONDS` 和 `EXTERNAL_API_RETRY_MAX_SECONDS` 控制退避。外部调用重试、翻译格式校验重试和 worker 任务重试分别计数。

## 验证和修改建议

| 改动范围 | 建议先运行 |
| --- | --- |
| 角色、入队、数据迁移、资源访问 | `python scripts/verify_backend.py --suite smoke` |
| 查询、分块、融合、证据与排序 | `python scripts/verify_backend.py --suite retrieval`，再运行 `python scripts/benchmark_retrieval.py` |
| 跨论文正文搜索 | `python scripts/test_library_search.py`，用 `--benchmark .verify/library-search.json` 另测 24,000 个片段 |
| 联合启动器与中断退出 | `python scripts/test_local_launcher.py`，需要系统允许查询本进程树的 TCP 监听端口 |
| 集成回归 | `python scripts/verify_backend.py --suite all`，包含本地 Chroma 与模拟 SDK 测试 |
| 页面及真实后台任务 | `python scripts/verify_ui.py --browser msedge --output .verify/ui` |
| 问答、引用、反馈、卡片和翻译 | `python scripts/verify_model_ui.py --browser msedge --no-screenshots --output .verify/model-ui` |
| 生产配置与心跳 | `python scripts/doctor_backend.py --json`、`python scripts/worker_health.py` |

默认后台套件不会读取真实 `.env`，每个检查脚本获得独立运行目录。单独运行其他历史脚本前检查它们的依赖和写入目标。真实模型连通性脚本、含真实文档的评估和生产迁移需要独立授权与配置。`scripts/eval_retrieval.py` 可读取实际索引与 JSONL 标注集，禁用 LLM 重排也可能触发查询向量接口。

新增回归用例放在 `scripts/test_*.py`，在 `scripts/verify_backend.py` 注册。启动浏览器验收期间避免改动应用文件，脚本用代码摘要确认测试期间的版本。详见[浏览器验收说明](../.claude/skills/verify-papermate/SKILL.md)。
