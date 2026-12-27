# PaperMate 单机部署与恢复

推荐在一台带本地持久磁盘的主机上运行一个 Web 服务和一个默认 worker。二者共享同一套 SQLite、PDF、解析结果与本地索引。仓库提供的 Compose 配置仅把 Web 端口映射到主机回环地址。远程访问请由受控的 HTTPS 入口转发。

如果已有数据，先读[升级已有实例](#升级已有实例)。原生 Python 启动方法见 [README](README.md#第一次启动)。

## 首次部署

以下命令在 Linux 主机上的仓库根目录执行，要求已安装 Docker 与支持 `--wait` 的 Compose 插件。用拥有这个目录的普通部署账户操作。先确认当前目录、挂载点、可用空间和端口。

```bash
pwd
docker compose version
df -h .
id
umask 077
mkdir -p data logs backups
if [ ! -e .env ]; then
  cp .env.example .env
  printf '\nPAPERMATE_UID=%s\nPAPERMATE_GID=%s\n' "$(id -u)" "$(id -g)" >> .env
fi
```

### 配置

- Compose 设定 `APP_ENV=production`，默认关闭自助注册。建议保留该设置并用维护命令创建账户。需要邀请注册时，同时配置 `PAPERMATE_ALLOW_REGISTRATION=true` 和单独的 `PAPERMATE_REGISTRATION_CODE`。
- 需要模型问答但只用 BM25 检索时，设置 `EMBEDDING_ENABLED=false`。即便宿主环境已有智谱或兼容接口的凭据，也不会启用向量请求。保留 `PAPERMATE_OFFLINE=false` 才能调用配置的问答服务。容器默认包含完整依赖，直接安装 Python 环境时可以选择 `requirements-models.txt`。
- 如只在本机解析和搜索，将 `PAPERMATE_OFFLINE=true` 写入 `.env`。在线模式只开启获准使用的提供方。`PDF_PARSE_PROVIDER=auto` 在存在 MinerU 凭据时会上传 PDF。若仍要本地抽取文本，请显式使用 `pymupdf`。
- 处理问答反馈需要独立的 `PAPERMATE_ADMIN_PASSWORD`。旧环境的 `PAPERMATE_APP_PASSWORD` 仅作为该项的兼容回退。普通登录仍使用个人账户密码。
- 默认的 `DATA_DIR=data` 和 `LOG_DIR=logs` 对应容器中的 `/app/data` 和 `/app/logs`。修改路径时，确认两个服务中的实际绝对路径和挂载一致。不要将 Windows 路径写进 Linux 容器。
- 未设置 UID 和 GID 时，两个容器按 `10001:10001` 运行。现有目录应按实际属主填写环境变量，保证数据、日志与备份目录可写。部署账户和容器均使用非 root 身份。
- 同时保护 `.env`、数据库、原文、备份和日志。日志可能包含论文标识、路径和服务错误上下文。不要公开日志、完整环境或展开后的 Compose 配置。

### 启动和验收

```bash
docker compose config --quiet
docker compose up --build -d --wait --wait-timeout 150
docker compose ps
curl -fsS http://127.0.0.1:8501/_stcore/health
docker compose exec -T papermate-worker python scripts/worker_health.py
docker compose exec -T papermate python scripts/doctor_backend.py
```

如果更改过 `PAPERMATE_HOST_PORT`，把主机侧 `curl` 端口换成实际值。Web 检查应返回 `ok`，worker 检查须列出 `parse`、`index`、`translate`、`card` 和 `eval`。诊断脚本会执行目录写入探测和必要的数据库初始化，`--json` 输出结构化结果，`--strict` 也将警告视为失败。主动关闭的在线服务请结合当前配置判断。

在交互终端创建首个账户，下面的 `reader01` 是示例用户名，密码通过隐藏提示输入。生产环境新密码至少 12 位。此命令需要终端，保留默认 TTY。

```bash
docker compose exec papermate python scripts/provision_user.py reader01
```

首次登录会创建个人团队和项目。要加入已有团队，请由该团队管理员按用户名添加。新建账户不会自动获得已有团队或归属不明的历史论文。完成部署后，用一份可用于测试的文本型 PDF 检查导入、任务完成、原文查找、页码跳转和笔记回读。

## 反向代理

下面的 `location` 放入已有证书、域名和访问控制的 Nginx HTTPS 虚拟主机。`map` 放在 `http` 层，整个应用使用站点根路径。若改了端口，保持 `proxy_pass` 与主机映射一致。代理上传上限为 multipart 留有余量，单篇仍由 PaperMate 限制。

```nginx
map $http_upgrade $papermate_connection {
    default upgrade;
    ''      close;
}

# Add this block inside the HTTPS server.
location / {
    proxy_pass http://127.0.0.1:8501;
    proxy_http_version 1.1;
    proxy_set_header Host $http_host;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection $papermate_connection;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 900s;
    proxy_send_timeout 900s;
    proxy_buffering off;
    client_max_body_size 210m;
}
```

应用前检查 Nginx 配置，验证 HTTPS 登录、WebSocket 长连接、上传和下载。不要为解决代理错误关闭 XSRF 保护。不要为 `data`、`logs` 或备份配置静态文件路由。

## 只读核查

在升级前查看现有表结构、缺列和队列状态时可运行 `python scripts/doctor_backend.py --read-only`。它会跳过写入探测和迁移，以 SQLite 只读连接打开已存在的数据库。数据库缺失时会返回错误。旧库缺少新版字段时也会显示错误，应结合版本差异查看，先不要对原库执行迁移。

新版本完成迁移后，可在暂停写入时运行 `python scripts/doctor_backend.py --check-files --json`。容器内运行时在命令前加上 `docker compose exec -T papermate`。此模式自动使用只读连接，检查 SQLite、外键、PDF 长度及已存摘要、已发布的 Markdown 和图片路径，以及明确标记为 BM25 的索引是否与正文一致。报告给出错误计数和最多 20 个论文编号。旧论文缺少摘要时只检查 PDF 路径与长度，`pdf_digests_verified` 是实际通过摘要校验的篇数。大库会逐篇读取 PDF 和关键词索引，应避开业务高峰。

检查不修复数据，也不加载 Chroma 或请求外部模型。备份归档完整性和库内引用一致性是两项独立检查。缺失附件需核对挂载或历史备份，关键词索引不一致可在论文库重建。`--strict` 会让警告也返回非零退出码。

### 原始 PDF 丢失或校验失败

暂停对应的解析任务，保留现有文件和备份。在工作台的 PDF 阅读页核对并补回最初上传的原件。新副本会写入上传目录并重新关联，旧路径不再使用。补回后再运行一次只读文件核查。没有摘要的历史记录应通过已核验的备份恢复。

配置在线解析或向量服务时，解析进程会在上传目录创建临时副本，逐块校验后再使用，正常结束即移除。请为同时运行的解析进程留出所需空间。服务异常退出时可能留下 `.source-` 开头的临时目录，按原始论文的保密级别保管。请勿在任务运行期间清理或备份这些目录。

## 可选的论文库正文加速

论文库中的“搜索正文”默认直接匹配 SQLite 中的论文片段。文献积累较多、经常搜索人名或实验编号时，可用下列维护命令建立跨论文的候选索引。单篇阅读器的关键词检索继续使用 BM25。两种索引可分别维护。

索引需要 SQLite 提供 FTS5 和 trigram 支持，会占用额外空间并增加写入开销。`status` 仅读取数据库。首次建立、重建或停用前，请等待运行中的任务结束，按下节停服并备份。使用与应用相同的配置和 Python 解释器。

```bash
python scripts/library_search_index.py status
python scripts/library_search_index.py build
python scripts/doctor_backend.py --check-files
```

`enabled` 表示启用，`disabled` 表示保留普通搜索。更新或删除片段时，数据库会同步更新候选索引。高频词、少于三个字符的查询仍可直接查原文。`--check-files` 会检查片段和索引映射是否一致。需要修复映射或显示 `incomplete` 时，停服备份后再次执行 `build`。若提示 `conflict`，请先检查同名对象，工具不会覆盖它们。

备份中包含该索引。迁移到不支持 FTS5 trigram 的 SQLite 环境前，先在原环境停服备份，运行 `python scripts/library_search_index.py disable`，再创建用于迁移的新备份。`disable` 只移除加速表和同步触发器，保留论文、片段和笔记。若已在目标环境看到 `unavailable`，请切回支持该功能的 SQLite 版本处理。

## 停服备份

1. 暂停新操作，确认团队和项目，等待运行中任务结束。若有多位用户，通知他们保存草稿。检查任务中心或诊断输出，特别注意尚未到期的重试任务。
2. 停止所有会写入这套数据的进程，包括单独启动的脚本。默认备份工具要求数据库位于 `DATA_DIR` 内，PDF、Markdown、MinerU、BM25 和 Chroma 目录也必须是其普通子目录。
3. 预留数据库快照、归档文件及校验所需的临时空间。以下命令适用于已经包含 `scripts/backup_runtime.py` 的 Compose 镜像。分步执行，遇到失败停止。

```bash
docker compose stop papermate papermate-worker
archive="papermate-$(date -u +%Y%m%dT%H%M%SZ).zip"
docker compose run --rm --no-deps -v "$PWD/backups:/app/backups" papermate \
  python scripts/backup_runtime.py create --output "/app/backups/$archive"
docker compose run --rm --no-deps -v "$PWD/backups:/app/backups:ro" papermate \
  python scripts/backup_runtime.py verify "/app/backups/$archive"
```

原生安装使用同一套配置，在停止 Web 和 worker 后运行 `python scripts/backup_runtime.py create`。默认存入项目的 `backups` 目录。用 `python scripts/backup_runtime.py verify 备份文件路径` 重新检查。

工具用 SQLite 备份接口获取含已提交 WAL 变更的快照，记录文件大小和 SHA-256，解包检查数据库完整性及外键。存在运行任务、目录链接、备份期间数据变化、同名目标或校验失败时，先解决原因再备份。工具没有覆盖自定义外部数据目录和其他业务文件。单独保管对应代码版本、环境配置与凭据。归档包含账户和研究内容，需要受控存储，校验和不能代替可信来源与加密保护。

仅进行例行备份时，验证完毕后执行 `docker compose up -d --wait --wait-timeout 150`，再复查两项健康检查。

## 回收站与个人资料

个人用户可在「账户与设置 → 导出我的研究资料」下载当前项目的离线 HTML 和 JSON。该 ZIP 为可读明文，无需登录即可打开。它只保留所选个人记录，无法用于恢复服务器。离职或调整权限前，请根据团队的数据管理要求处理已有下载。

回收站里的论文仍存在于原有数据库与文件目录。存储预算和备份需要包含这些论文。应用内没有定时清空操作。已暂存的个人草稿、旧版笔记、摘录、PDF 批注、专题和检索条件也在数据库内，限制备份目录的读取权限。停止服务前提醒用户离开正在输入的笔记框，并确认已经暂存或保存。临时体验模式退出时仍会清除整个临时资料库。

## 升级已有实例

本次升级会创建回收站表、可用论文视图、个人草稿、笔记历史与摘录表，并补充笔记保存时间、个人 PDF 批注、检索条件、研究专题、专题证据和任务处理配置。原笔记仍是当前正式版本。升级前没有记录的旧版本无法追溯。请一起更新网页与后台，旧版进程不了解回收站，可能继续访问已移除的论文。回退时停掉新进程，恢复同一份备份里的数据库、文件和索引及对应旧代码。

- 记录当前代码提交、镜像、配置和实际挂载。先停止写入并完成备份。旧镜像没有备份脚本时，在停服状态下用原有工具对完整数据卷做快照，保留 SQLite 主文件、可能存在的 WAL 和全部附件。确认可恢复后再继续。
- 核对 `git status --short --branch`、`git branch -vv` 和目标分支。确认工作树干净、上游正确且可以快进后，执行 `git pull --ff-only --no-rebase --no-autostash`。存在本地变更、分叉或部署使用固定版本时，按该实例的发布流程处理。
- 比较 `.env.example` 与当前配置的变量名，保留已有值。旧版使用 root 写入的挂载目录需要按实际属主检查容器读写权限。新增的 Compose 配置默认关闭注册、仅监听主机回环地址，检查原访问入口。
- 执行首次部署中的构建和验收命令。启动和诊断可能升级数据库。迁移遇到无法安全保留的未知字段会中止，先保留原库和错误信息。检查历史论文归属、用户权限、PDF 和译文路径、笔记、卡片与检索。无法确定归属的旧记录需要管理员根据真实来源处理。
- 升级检索逻辑后可在论文库分批重建索引。保留原始 PDF，确认新索引能查回代表性问题，再继续下一批。改变解析或分块方式时才需要重新解析，成功后旧译文会解除关联。

### 升级前后的待处理任务

- 先检查任务中心，尽量让原有任务完成。不要用旧版后台连接已迁移的数据库。网页和后台共用一套配置，更新端点、提供方、模型或向量维度后请一起重启。
- `worker_health.py` 用当前配置检查各处理线程的最近心跳。`doctor_backend.py` 的队列检查还会报告 `different_profile_count`，代表与当前配置不兼容的等待任务数。配置不同的等待任务不会被当前 worker 领取，也不会消耗尝试次数。
- 升级前没有服务记录的任务只能自动进入本地处理路径。如果要用外部服务运行，先在任务中心取消旧任务，再核对发送范围并确认按当前配置重试。取消解析也会结束相关等待任务。重试上传产生的解析任务时会重新安排索引。
- 单纯轮换同一服务的有效凭据不会改变任务路由。配置摘要不保存密钥，不能替代服务接收方的权限和数据留存审查。账户退出不会自动取消团队的后台任务。要停止后续调用，请在任务中心取消。已经到达外部服务的请求无法撤回。

## 恢复演练和回退

只使用可信备份。下面的 `archive` 沿用备份步骤中的文件名，也可以在新的终端中先把它设为要恢复的真实文件名。目标必须不存在。恢复会先检查所有文件，再把校验通过的结果放入新目录，当前服务路径保持不变。

```bash
test -n "$archive" && test -f "backups/$archive" &&
docker compose run --rm --no-deps -v "$PWD/backups:/app/backups" papermate \
  python scripts/backup_runtime.py restore "/app/backups/$archive" --to /app/backups/restored-data
```

原生安装可运行 `python scripts/backup_runtime.py restore 备份文件路径 --to backups/restored-data`。核对恢复报告的论文数、数据库及附件。需要正式切换时，停止全部写入，另行保留当前数据，将恢复目录接到原有数据挂载点，并使用匹配的代码和配置启动。数据库中的文件引用可能是绝对路径。默认恢复保留这些引用，适合将恢复目录接回原有挂载点。

### 换目录或换系统

当网页和 worker 将从一个新的绝对路径读取数据时，使用 `--relocate-from` 指定备份时实际使用的 `DATA_DIR`。下面示例假设备份来自 Windows 的 `D:\PaperMate\data`，恢复后进程直接读取 `/srv/papermate/data`。请替换为实际路径。对于使用挂载卷的容器，以**进程在容器内看到的路径**为准，不能用宿主机目录代替。

```bash
python scripts/backup_runtime.py restore "backups/$archive" \
  --relocate-from 'D:\PaperMate\data' --to /srv/papermate/data
```

转换仅作用于校验后的新副本，覆盖论文和片段的文件引用以及待运行或可重试任务的路径参数。原始文本、历史任务结果和索引中的历史元数据保留原样。旧目录不匹配、跨论文引用、文件缺失或目标已存在时会停止。该命令不会改动服务配置。请保留原有子目录结构，在新进程的配置中核对 `DATA_DIR`、数据库、PDF、Markdown、BM25 与 Chroma 路径，再运行 `python scripts/doctor_backend.py --read-only --check-files`。检查原文、图片、摘录和待处理任务，跨系统搬迁后按需要重建检索索引。

需要回退时，同步还原迁移前的数据和对应版本的镜像。再次检查健康状态、账户、权限、原文、索引和队列后再开放访问。恢复后请保留原数据，直到完成业务核验。

## 运行排查

| 症状 | 检查顺序 |
| --- | --- |
| 能登录但一直等待 | `docker compose ps`，再执行 worker 心跳检查。确认两个容器使用相同的数据库与目录，查看 `docker compose logs --tail=100 papermate-worker` |
| 提示数据库或目录不可写 | 核对挂载点、UID/GID、磁盘空间和父目录权限。不要通过开放所有目录权限处理 |
| PDF 没有可提取文字 | 本地解析需要文本层。可直接在页面查看 PDF，或在有授权时配置 OCR 服务后重新解析 |
| 只能关键词检索 | 核对向量凭据、维度、模型和任务结果。修正后重建索引 |
| 反馈页无法打开 | 检查当前团队角色、管理密码是否已配置及配置是否已重载。修改 `.env` 后重新创建容器 |
| 页面重连或大文件上传失败 | 检查 WebSocket 转发、主机端口、代理超时及上传限制 |
| 需要回收孤立文件 | 停服并完成备份，运行 `python scripts/cleanup_runtime_data.py` 预览。核对范围后才考虑 `--apply`。该脚本不会重建或清空 Chroma |

`scripts/worker.py --recover-running` 会主动重排运行中的任务，仅在确认所有原执行进程都已停止后使用。通常只需启动默认 worker 并等待过期任务恢复。
