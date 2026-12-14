# NeuroChess 训练数据仓库

在香港 ECS 上做一次转换和必要的标注，把训练分片传到 Google Drive。每次实验按来源和 split 选择需要的行数，恢复为训练器现有的 `.npy`。旧数据登记来源和索引，已经付过计算成本的新标注优先保存。

## 六种来源

| 来源 | 处理 | 增量单位 |
| --- | --- | --- |
| Kovax BT4 | 直接使用已有 teacher 标签。下载成对 Parquet，验证对齐、版本和走法编码，转换一次。 | 数据集 revision、base 和 teacher 对象标识及 teacher 版本。优先跳过已完成的文件对，下载前判断。 |
| ChessBench | 直接使用上游 action-value 标签。下载指定 Bag 分片，转换一次。 | 官方 split、分片号和内容校验值。 |
| Lichess Eval | 复用上游 Stockfish 分析。只检查合法性、depth、knodes 和 PV，再转换为训练目标。 | 同一 URL 的快照。记录上游日期、ETag 或内容哈希。 |
| Syzygy 3–5 子 | 表库下载一次、校验后复用。生成训练样本时按固定配方抽样，查表得标签。 | 表版本、子力分布、种子和半回合规则。 |
| Lichess rated PGN | 过滤棋局并抽取合法局面。P 可以使用实战着法。需要 P/Q/V 的训练配方才调用 Stockfish。 | 月份、对局 ID、采样配方和标注版本。 |
| Lichess Puzzles | 应用 CSV 的第一步后取解题方局面。直接复用解题着法做 P，需要多走法 Q 或局面 V 时才调用 Stockfish。 | PuzzleId、与标注有关的 FEN/走法内容和标注版本。 |

Lichess 标准棋谱按月独立发布，整月切换时从该月开头读取。不同月份仍可能形成相同棋局位置。Eval 和 Puzzles 是同一个下载入口的更新版。Eval 的条目可以包含同一位置的多个评估。上游说明没有提供跨快照不重叠、稳定行序或增量文件的保证。现有采集器的 `--lichess-eval-skip` 会真的解压并读过每一行。新月份的 PGN 可显式使用 `--lichess-games-month YYYY-MM --lichess-games-skip 0`。 [Lichess 数据库](https://database.lichess.org/) · [Kovax BT4 数据卡](https://huggingface.co/datasets/NightWinkle/lc0-kovax-distill) · [ChessBench 下载目录](https://github.com/google-deepmind/searchless_chess#downloading-the-datasets)

## 采集和去重策略

1. 优先复用已经转换或标注好的分片。新增采集前按来源对象标识查账本。例如，Kovax 跳过已经消费过的 Parquet 对，ChessBench 从未消费的官方分片开始，PGN 选未处理的月份。
2. Eval 只有在池子不足时才处理已更新的快照。在香港做一次顺序解压、筛选和分片。后续取数读取分片目录。快照更新后如需精确找出新增或改评的局面，仍需比较两个快照的内容或使用上游差分。两个快照的月份和行偏移无法替代这个判断。
3. 同一个训练批次可做便宜的局面去重。历史训练数据相交时记录比例，默认允许复用。明确要求「全新数据」的实验启用单独的历史排除索引。棋谱和题库的昂贵标注应按标签配方复用，理想的查账键含局面键、引擎版本、节点数和 MultiPV，在送给引擎之前查询。修改配方时生成独立标签版本。
4. train/val/test 继续按固定规则切分，训练时严格排除评测集（Iron Gate 和对弈开局等）。独立测试还应避免棋局或题目级泄漏，例如同一棋局相邻位置跨 train/test。旧批次的 split 保留，已有模型的固定评测集也继续使用。

数据目录最多一层来源名，然后是 `train-*.npy`、`val-*.npy` 和 `test-*.npy`。本次本地打包使用已合并的数据，其中 Kovax 的 1,200 万条来自已有数据。采集账本和跨快照增量化是后续采集器工作。本次工具负责将现成采集输出打包、校验、发布和取回。

## 分片和传输

`catalog.json` 列出来源、split、行数、大小和 SHA-256，同时保存原训练 manifest 和来源信息。默认将最多八个现有的 16,384 行分片合成一个传输文件。用 `--parts 1` 可以选更细的粒度，适合经常取很小的子集。每个文件单独 Zstd 压缩，含行结构描述和恢复该片需要的全部字段。打包时将棋子压到 4 bit、走法保留原始顺序和数值，省掉可重建的填充，把 Q 标签掩码按位保存。浮点保持原始位模式。遇到不满足紧凑编码条件的旧布局时，分片携带保留原始位模式的 NumPy 表示。

本地 V4 合并集的 27,206,208 条记录打成 218 片，原始 NumPy 文件合计 52.70 GB，压缩数据合计 2.34 GB，减少 95.6%。其中 1,000 万条 Lichess Eval 从 19.37 GB 压到 0.779 GB。全量分片已用 SHA-256 校验包体，并逐字节比对解码后的记录。选择 Lichess Eval 训练集的 `1000000:1250000` 范围只需三片，合计 30.8 MB。

紧凑载荷从 `NCSP1\0\0\0` 开始，后接 NumPy 2.0 数组头和每行的 uint16 小端合法走法数。后续按 dtype 字段顺序写入。棋子相邻两格分别占一个字节的低、高半字节。moves、policy 和 q 在各自的列中按行连续存有效部分，保留原始 16 位表示。qmask 按同样的有效槽位顺序以高位优先打包。常规字段和棋子、走法、浮点列按字节位置分列。解码时补回 moves 的 -1 和其他走法字段的零。保留原始表示的分片直接从 NumPy 2.0 文件头开始。

上传每个版本到独立目录。完成所有载荷后再发布目录文件。相同版本的上传可重试。读取时只下载目录和所选分片，先核对大小与 SHA-256，再恢复 `.npy`。支持选开头的 N 行、整个 split，或者按目录顺序 `START:STOP` 选择任意范围（从零开始，右端不含）。边界文件在本地裁到精确行数，传输粒度为一片。多个来源和 split 可在一次命令里一起选择。

香港 EIP 若按流量计费，上传 Drive 的公网出站字节计费。购买前用账户订单预览确认香港地域、ECS、EIP、计费方式和代金券各自的适用范围。传输使用 Drive API 的二进制文件，通过 rclone 处理。长期任务用自己的 OAuth 客户端，已有下载日志中使用的共享客户端有退役提示。 [华为云 EIP 计费](https://support.huaweicloud.com/intl/en-us/eip_faq/faq_eip_0017.html) · [代金券适用限制](https://support.huaweicloud.com/intl/en-us/usermanual-billing/coupon_topic_00000008.html) · [Drive 上传](https://developers.google.com/workspace/drive/api/guides/manage-uploads) · [rclone Drive 配置](https://rclone.org/drive/#making-your-own-client-id)

## 旧训练集留档

正在训练的数据使用原始 `.npy`。停用的训练集可保留一个标准 `.tar.zst` 和一个外置 JSON 索引。索引可直接查看来源、split、行数、原始分片路径和 SHA-256。归档保留原分片布局和 manifest，适合恢复依赖旧分片游标的实验。

本机的 V3 已按此方式归档。2,010 万条样本和原目录元数据合计 38.93 GB，归档为 1.88 GB。核对归档内的全部文件后释放了约 37.06 GB 磁盘空间。

```bash
jq '{rows, shard_count, sources: (.sources | map_values(.counts))}' \
  data/archives/fresh-v3-colab.index.json
tar --zstd -xf data/archives/fresh-v3-colab.tar.zst -C data
```

V4 归档同时保存 `fresh-v4` 和 `fresh-v4-new` 的原路径及分片顺序，52.70 GB 的展开数据压为 2.87 GB。Kovax 在包内保存一次，由两套数据共用。按行区间取回可继续使用此前的 V4 传输分片。若使用原实验的 checkpoint 游标，则恢复这个归档的原分片布局。

```bash
jq '{stored_rows, stored_shards, datasets: (.datasets | map_values(.counts))}' \
  data/archives/fresh-v4.index.json
tar --zstd -xf data/archives/fresh-v4.tar.zst -C data
```

在本机恢复 V3 的原路径后，旧 V4 混合集和 V5 蒸馏数据集内指向 V3 的链接也会恢复。迁移到其他目录时，可在 V4 索引的 `target_relative_to_data` 字段查看链接目标，再按新路径重建链接。

## Syzygy 残局库

`data/syzygy-3-5` 提供完整的 3–5 子残局库，包含 145 个 WDL 文件和 145 个 DTZ 文件。`SHA256SUMS` 记录 [Lichess 上游校验值](https://tablebase.lichess.ovh/tables/standard/sha256)，可在库目录运行 `sha256sum --check SHA256SUMS`。引擎仍通过 `--syzygy` 指定该目录，旧进程可在下次启动时重新加载目录。

## 本地和容器操作

在仓库根目录构建一次 Linux amd64 CPU 镜像。镜像包含 CPU 数据收集器、Stockfish 18、用于 Kovax 的 PyArrow、Zstd 和 rclone。部署机可以用 `docker load -i neurochess-data-v2.tar.gz` 加载镜像。Syzygy 表、下载缓存、任务状态和产出使用挂载卷，Drive 凭据通过单独的配置目录挂载。

服务器用一个命令完成下载、标注、打包和发布。以下示例采集 2026 年 11 月的标准棋谱。标注达到目标行数后才打包，分片上传完后才发布目录。中断后重跑相同命令，任务重用已保存的数据，打包完成的任务直接重试发布。

```bash
docker run --rm \
  -v "$PWD/data:/work" \
  -v "$HOME/.config/rclone:/config" -e RCLONE_CONFIG=/config/rclone.conf \
  neurochess-data:v2 python -m scripts.data_worker \
  --work-dir /work/job-2026-11 --raw-cache /work/raw-cache \
  --destination gdrive:chess/datasets/2026-11 \
  --download-ahead-mib 512 -- \
  --sources lichess_games --lichess-games-month 2026-11 \
  --quota-lichess-games 100000 --sf-workers 4 \
  --exclude-keys /work/iron-gate-v4/exclude-keys.bin
```

Lichess 的 HTTP 生产者持续写入磁盘，消费者独立解压并给标注进程供料。缓存保留已下载的压缩前缀，重跑时核对 ETag 或 Last-Modified 与长度，再按字节续传。读前缓冲默认上限 512 MiB，磁盘缓存还会保留已经消费过的前缀。日志分开显示下载速率与缓冲已满的等待。缓冲持续空且下载速率低时，优先测数据源到云机的线路。缓冲频繁满时，优先看解压、过滤和 Stockfish 的消费速度。 [Lichess 标准棋谱镜像](https://database.lichess.org/standard/)

在部署机用同一个上游 URL 测一段压缩字节，可以单独观察不含标注的下载速度。

```bash
curl -fsSL --max-time 60 --max-filesize 16777216 -r 0-16777215 \
  -o /dev/null -w 'HTTP %{http_code}, %{size_download} bytes, %{speed_download} B/s\n' \
  https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst
```

```bash
docker run --rm -v "$PWD/output/data-packages:/packs:ro" neurochess-data:v2 \
  python -m scripts.data_shards plan /packs/fresh-v4-merged-v1 --take lichess_eval/train=250000
```

这个命令把宿主机的打包目录只读挂进容器，按目录计算要取的文件和字节数。

```bash
docker build --platform linux/amd64 -f Dockerfile.data -t neurochess-data:v2 .
docker run --rm -v "$PWD/data:/work" neurochess-data:v2 \
  python -m scripts.prepare_local_data --out /work/ingest-2026-11 \
    --sources lichess_games --lichess-games-month 2026-11 --lichess-games-skip 0 \
    --quota-lichess-games 100000 --stockfish /usr/local/bin/stockfish --sf-workers 4 \
    --exclude-keys /work/iron-gate-v4/exclude-keys.bin
docker run --rm -v "$PWD/data:/work" neurochess-data:v2 \
  python -m scripts.data_shards pack /work/ingest-2026-11 /work/pack-2026-11
```

下面用已配置的 `gdrive` remote 举例。通过容器访问时，将其配置目录挂载并设置 `RCLONE_CONFIG=/config/rclone.conf`。取数机器只需要 Python 3.11+、NumPy、zstandard 和 rclone，或者用同一镜像。脱离目录恢复单片只需要 Python、NumPy 和 zstandard。

```bash
python -m scripts.data_shards pack data/fresh-v4-new output/data-packages/v4-v1
python -m scripts.data_shards publish output/data-packages/v4-v1 gdrive:chess/datasets/v4-v1
python -m scripts.data_shards plan gdrive:chess/datasets/v4-v1 \
  --take lichess_eval/train=1000000:1250000 --take lichess_eval/val=all
python -m scripts.data_shards fetch gdrive:chess/datasets/v4-v1 data/v4-subset \
  --take lichess_eval/train=1000000:1250000 --take lichess_eval/val=all
python -m scripts.data_shards unpack train-000000.ncs.zst train-000000.npy
```

`fetch` 要求新输出目录，避免把不同的取数配额混进同一训练集。下载缓存按 SHA-256 寻址，可供多轮实验复用。若恢复训练 checkpoint 里的采样游标，使用与原 checkpoint 相同的分片布局。已经全量打包的训练集改成较大的物理分片后，新训练可以直接使用，旧 checkpoint 的游标绑定原来的分片顺序。
