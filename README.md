# PaperMate

PaperMate 把 PDF、检索证据、私人笔记和文献卡片放在同一个工作台。你可以从论文库找到某个指标，跳回论文核对，再把带页码的片段摘到笔记里。支持单人本地使用和单机上的小团队协作。

**阅读文本型 PDF 无需 API 密钥。** 本地模式用 PyMuPDF 解析 PDF，用 BM25 检索正文。需要 OCR、模型问答、翻译、语义检索或自动生成卡片时，再单独开启相应服务。

[部署、升级与备份](DEPLOYMENT.md) · [开发与架构](docs/BACKEND_ARCHITECTURE.md) · [配置模板](.env.example) · [浏览器验收步骤](.claude/skills/verify-papermate/features/README.md)

## 第一次启动

以下命令在项目根目录执行，使用 Python 3.12。已有数据的实例请先按[升级步骤](DEPLOYMENT.md#升级已有实例)备份。启动程序会初始化或迁移数据库。

### Windows PowerShell

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -c requirements.lock -r requirements.txt
.\.venv312\Scripts\python.exe -m pip check
.\.venv312\Scripts\python.exe scripts\run_local.py --offline --port 8501
```

### Linux 与 macOS

```bash
python3.12 -m venv .venv312
. .venv312/bin/activate
python -m pip install -c requirements.lock -r requirements.txt
python -m pip check
python scripts/run_local.py --offline --port 8501
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)，注册账户，选择一篇带可选中文字的 PDF。首次登录会建立个人团队和默认项目。启动器同时运行网页与后台进程，按 `Ctrl+C` 一起停止。端口冲突可使用 `--port 0`，再打开终端打印的地址。

### 使用临时体验版

Windows 安装好上面的 `.venv312` 依赖后，可直接双击 [PaperMate-Preview.cmd](PaperMate-Preview.cmd)。启动器会选择空闲端口，等网页和后台进程就绪后尝试打开浏览器。保留终端窗口，结束体验时按 `Ctrl+C`。

也可以跳过第一次启动中的最后一行，改用下面的命令并打开终端显示的网址。给启动命令加 `--open` 可自动打开网页。

```powershell
.\.venv312\Scripts\python.exe scripts\run_local.py --preview
```

注册一个临时测试账户，在工作台点“导入示例论文”。搜索 `Marigold`，点击“回到原文”核对第 2 页，再试试收藏、书签、标签和文献卡片。示例研究和图表数据均为虚构。此模式跳过项目 `.env`，使用独立的临时目录，停用外部文档与模型服务。按 `Ctrl+C` 正常退出后，体验账户、上传、笔记和索引一起清除。需要留下的内容请先下载。

### 使用自己的论文库

后续启动只需运行第一次启动中的最后一行。`--offline` 会停用外部解析与模型服务，保留当前配置的数据目录、账户和任务队列。想使用一次性的空白资料库，请选择临时体验版。不要在有在线任务排队的实例中混用不同配置的后台进程。

## 用一篇论文试读

1. **导入。** 在“论文工作台”选择一个或多个 PDF，选中后自动保存并排队。相同项目中内容完全一致的文件会复用已有论文。单篇默认上限 200 MB，可用 `PAPERMATE_MAX_UPLOAD_MB` 在 1–200 之间调低。
2. **阅读。** 在工作台用“目录”定位章节，在“排版”中选择字号、字体、纸色和双语对齐方式。点击“保存为默认排版”后，下次登录仍会使用这套设置。可切换为专注阅读或仅显示研究工具。PDF 模式按页加载，支持为每篇论文设置一个私人书签。勾选保留插图后，本地模式会尝试提取正文页中的内嵌位图，完整布局、矢量图和复杂表格请对照 PDF。
3. **核对。** 在“查找原文”中输入关键词或图表编号，展开证据，点“回到原文”。也可从“浏览全部片段”按章节查看已解析内容，无需等待索引。已配置模型时，在“问答”里提问，展开原文依据核对页码和上下文。系统会提示回答里不存在的片段编号，语义是否支持结论仍需人工判断。
4. **整理。** 用“摘到笔记”收集片段，选择“待读”“在读”或“已读”。在“我的标签”输入分类并按回车，单篇最多 12 个。摘录先进入草稿，点“保存笔记”才会持久化。多窗口同时编辑时会提示冲突。可以导出 Markdown，手工创建卡片，或用已配置的模型生成。
5. **找回。** 论文库支持按项目、阅读状态、收藏、处理状态等筛选，也可以搜索文件名、自己的标签、笔记和正文。“更多筛选”支持按完整标签筛选。任务中心显示队列、错误、尝试次数及项目覆盖情况。取消运行中的任务会阻止迟到的结果发布，已经发出的外部请求仍可能计费。

### 导出文献与笔记

在“文献卡片库”设置卡片库、关键词、年份和研究领域，选择“导出格式”。下载包含所有符合筛选条件的可见卡片，包括其他分页。Markdown 保留每张卡片的正文，CSV 用七列对照研究问题、方法和数据集等内容。CSV 使用带 BOM 的 UTF-8 编码，对可能被电子表格识别为公式的单元格加上单引号。

BibTeX 和 RIS 仅使用卡片里已有的标题、作者、四位年份和研究领域。多位作者可用分号、顿号、换行或 ` and ` 分隔。卡片中没有出版类型、刊名或 DOI，导出时会使用通用条目类型。正式引用前请对照原文补齐信息。在“笔记”中还可以单独下载自己的笔记与问答记录。

### 与团队协作

团队是共享权限边界，项目用于在团队内整理论文。团队成员能查看团队论文。个人收藏、阅读状态、PDF 书签、标签、笔记和问答历史按用户隔离。卡片库默认私有，需要作者主动设为团队可见。共享库中的卡片由创建者编辑。

| 角色 | 可执行的操作 |
| --- | --- |
| 只读成员 | 阅读、搜索原文、收藏、记私人笔记、查看共享卡片 |
| 编辑成员 | 另可上传和删除论文、提交与处理任务、提问、维护自己的卡片 |
| 管理员 | 另可管理成员和项目、清空等待队列、经管理密码验证后处理反馈 |
| 所有者 | 拥有管理权限，普通成员管理操作无法移除所有者或改变其角色 |

提交问答反馈会把相关问题、回答、当时的引用节选、检索指标和备注提供给当前团队的管理员。负面反馈会生成待核查记录。用户可以搜索历史问答并查看自己反馈的处理状态。管理密码由 `PAPERMATE_ADMIN_PASSWORD` 设置，验证后可随时锁定，15 分钟后需要重新验证。

## 启用可选服务

首次创建配置时，在 PowerShell 执行 `if (-not (Test-Path .env)) { Copy-Item .env.example .env }`。只填写你要用的项目。系统环境变量优先于 `.env`，修改后重启网页和 worker。启用在线功能时，启动命令去掉 `--offline`，同时确认 `PAPERMATE_OFFLINE` 为 `false`。

| 目标 | 配置 | 外部服务接收的内容 |
| --- | --- | --- |
| 强制本地处理 | `PAPERMATE_OFFLINE=true` 或启动参数 `--offline` | 应用关闭外部文档与模型调用 |
| 只用本地 PDF 解析 | `PDF_PARSE_PROVIDER=pymupdf` | 解析本身在本机完成，其他模型功能独立配置 |
| 扫描件、OCR、复杂表格 | `MINERU_API_TOKEN`，`PDF_PARSE_PROVIDER=auto` 或 `mineru` | MinerU 接收 PDF |
| 语义分块和向量检索 | `EMBEDDING_API_KEY`、`EMBEDDING_MODEL`、`EMBEDDING_DIMENSIONS` | 用于分块、索引和查询的文本 |
| 问答、自动卡片和可选重排 | `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`、`RERANK_ENABLED` | 问题、相关片段或卡片上下文 |
| 中文翻译和双语对照 | `DEEPSEEK_API_KEY`、`TRANSLATION_ENABLED=true`、`TRANSLATION_MODEL` | 分段发送的论文 Markdown |
| 图片、表格与公式描述 | MinerU 解析时保留图片，配置 `VLM_API_KEY` 或 `DASHSCOPE_API_KEY` 和 `VLM_ENABLED=true` | 选中的视觉材料及相关上下文 |

`auto` 在有 MinerU 凭据时选择 MinerU，否则使用本地解析。指定在线服务后，服务异常会在任务中心显示。调整向量模型、维度或分块策略后，重新构建对应索引，分块变化还需要重新解析。仅成功构建一种索引时显示单路可检索。只有关键词索引也能查原文。

请先确认论文允许发送给所配置的服务。配置中没有预置可用的云端账户，模型名与接口地址需要和实际服务匹配。不要把密钥、论文、备份或运行日志提交到仓库。

## 运行与维护

下文的 `python` 均指安装好依赖的虚拟环境解释器。Windows 可用 `.\.venv312\Scripts\python.exe` 替代。需要分别观察日志时，在两个终端各运行一条命令。使用过联合启动器时先停止它。

```bash
python -m streamlit run app.py
python scripts/worker.py
```

| 目的 | 命令 |
| --- | --- |
| 检查近期后台心跳，不初始化数据库 | `python scripts/worker_health.py` |
| 查看已有数据库结构与队列，跳过初始化和写入探测 | `python scripts/doctor_backend.py --read-only` |
| 只读核对 PDF 摘要、正文、译文、图片和已记录的 BM25 索引 | `python scripts/doctor_backend.py --check-files` |
| 查看[可选正文搜索加速](DEPLOYMENT.md#可选的论文库正文加速)状态 | `python scripts/library_search_index.py status` |
| 检查配置、目录可写性、数据库和队列，可能执行数据库迁移 | `python scripts/doctor_backend.py` |
| 创建本地账户，密码由终端交互输入 | `python scripts/provision_user.py reader01` |
| 停止所有写入后创建备份 | `python scripts/backup_runtime.py create` |
| 预览孤立文件，不删除 | `python scripts/cleanup_runtime_data.py` |

默认数据库在 `data/papermate.db`，PDF 在 `data/uploads`，解析与译文在 `data/markdown`，索引在 `data/bm25` 和 `data/chroma_db`。日志位于 `logs/app.log`，每份默认 10 MB，保留 4 份历史文件。请将数据库和对应文件作为一个整体备份，具体步骤见[部署指南](DEPLOYMENT.md)。

## 开发验收

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check app.py config.py ui src scripts
python -m ruff format --check app.py config.py ui src scripts
python scripts/verify_backend.py --suite all
python scripts/benchmark_retrieval.py --output .verify/retrieval.json
python scripts/test_library_search.py --benchmark .verify/library-search.json
```

后台验收使用临时数据和模拟接口。检索基准的语料和查询由脚本生成，适合比较分词、排序和速度变化。评估真实论文需要单独准备标注集。最后一条命令需要 SQLite FTS5 trigram 支持，会用 600 篇合成论文对比启用正文加速前后的完整查询，并逐条比对结果。

有 Edge 的 Windows 机器可直接运行浏览器测试。其他环境可先执行 `python -m playwright install chromium`，再把 `--browser msedge` 改为 `--browser chromium`。

```bash
python scripts/verify_ui.py --browser msedge --output .verify/ui
python scripts/verify_ui.py --browser msedge --preview --no-screenshots --output .verify/preview-ui
python scripts/verify_model_ui.py --browser msedge --no-screenshots --output .verify/model-ui
```

第一条命令检查多尺寸布局、两人协作和完整阅读流程。第二条检查体验模式和示例论文。第三条使用本机临时模型接口，检查问答、引用、翻译、卡片和反馈处理。三条命令均在独立目录创建测试账户和论文，结束时停止自己的 Web 与 worker，输出目录保留验收报告。真实云端接口的可用性和生成质量需要另行验证。
