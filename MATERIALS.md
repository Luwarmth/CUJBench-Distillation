# 材料、实验口径与排障

从 [README](README.md) 开始。代码、数据、工具、模型与 Python 环境分开准备。项目不要求保留任何旧 SDPO 目录。

## 交接范围

| 材料 | 位置或取得方式 | 核查 |
| --- | --- | --- |
| Python、运行命令、测试 | `opd/`、`p0/`、`scripts/`、`tests/` | 核心单测、小型 Qwen 测试和 CPU 数值检查 |
| 原划分及校验清单 | `materials/split.json`、`benchmark.sha256.json`、`origin.json` | 51 TRAIN、17 DEV、17 TEST、2 健康，互不交叉。TRAIN 顺序固定 |
| 文本数据和原评分器 | Release 的 `CUJBench-text-P0-87.tar.gz` | 9,646,437 字节，解包后逐文件校验 |
| Linux x86_64 工具 | Release 的 `CUJBench-tools-linux-x64.tar` | 60 个原始 npm 包，逐个按 `tools.lock.json` 核对 SHA-512。不会运行安装钩子 |
| 版本与完整性 | `materials/release.json` 和 Release 的 `SHA256SUMS.txt` | 数据与工具包外层 SHA-256 |
| Qwen 权重 | 由接手机器提供的两个可读目录 | 下文给出模型规格。仓库不含权重 |
| Python 及依赖 | 两套 Python 3.11 环境，分别安装 `requirements.txt` 和 `requirements-mcp.txt` | GPU 驱动、匹配的 Torch 和 Python 包需由镜像或本地缓存提供 |

文本数据包包含原始数据和评分真值。评测时请保持真值与模型输入隔离。工具包保留原始发行包中的许可证及说明。没有把个人登录配置、API 密钥或运行轨迹放进交付材料。

## 数据目录

`benchmark` 指向下列相对路径的共同根目录。数据包解到尚不存在的新目录。解压失败请保留原记录，换个新目录重试。

| 相对路径 | 普通文件数 | 作用 |
| --- | ---: | --- |
| `code/upstream/harness/*.py` | 7 | 提示、工具、服务、分类、提交结构与评分器 |
| `data/scenarios/registry.json` 和 `data/scenarios/taxonomy/*.json` | 4 | 注册表、两套组件表及故障类型 |
| `data/scenarios/<场景>/context/alert.json` | 87 | 初始告警 |
| `data/scenarios/<场景>/tool_cache/*.json` | 1044 | 每题 12 份数据快照。保留截图工具元信息，文本模式不开放截图 |
| `data/scenarios/<场景>/ground_truth/*.json` | 174 | 原评分器读取的根因及参考记录。不得拼入调查提示或蒸馏目标 |

另有目录链接 `code/upstream/scenarios → ../../data/scenarios`，由解包器创建。请使用支持符号链接的 Linux 文件系统。

- 已有准确的快照时，在 `opd.prepare` 命令后加 `--benchmark /path/to/CUJBench`。不需要下载数据附件，仍须使用完全一致的原始文件。
- 已有工具时用 `--tools /path/to/tools` 指向 `opd.runtime` 创建的目录。数据包、工具包放在其他位置时分别用 `--archive` 和 `--bundle` 指定。
- 只有 Python 和外网时，可单独执行下面的工具恢复命令。下载中断可原样重试，已校验通过的包会被复用。也可把缓存转到离线机，准备命令附加 `--cache /path/to/cache --offline`。
- 内部重制数据可执行 `python -m opd.assets pack /path/to/CUJBench /private/new.tar.gz`。输出为白名单中的普通文件，去除原用户、组和时间戳。若压缩实现导致外层哈希不同，应先用 `opd.assets unpack` 解开并核对每个文件，再用 `--benchmark` 指向新目录。

```bash
python -m opd.runtime --cache "$WORK/tool-cache" --target "$WORK/tools"
# 可选，在联网机制作一个新的工具附件。目标文件不得已经存在。
python -m opd.runtime --cache "$WORK/tool-cache" --offline --export "$WORK/new-tools.tar"
```

三个入口为 Node 22.23.4 的 `node/bin/node`、Codex 0.124.0 的 `codex/vendor/x86_64-unknown-linux-musl/codex/codex`、百炼 CLI 2.8.4 的 `node_modules/bailian-cli/dist/bailian.mjs`。手工配置时填绝对路径，保留完整依赖树。运行时仅为本机回环地址生成临时 Codex 配置，使用无效的本地占位密钥。请勿填个人 API 密钥。工具通过 MCP stdio 与场景快照交互，运行环境须允许子进程和回环端口。

## 模型与 GPU

| 角色 | 预期快照 | 已核对的参考规格 |
| --- | --- | --- |
| 学生 | Qwen3.5-9B，版本 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 4 分片，775 个张量，数据区 19,306,216,416 字节，32 层 |
| 教师 | Qwen3.8-27B BF16，未量化 | 18 分片，1,199 个 BF16 张量，数据区 55,562,855,904 字节，64 层 |

两个目录都要有 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`model.safetensors.index.json` 及索引中的全部权重分片。模型路径用本地文件目录，不能用 HTTP 地址或 FP8 目录。两套数据区合计约 69.7 GiB，另需预留 Python 环境、轨迹、临时文件和检查点空间。

检查项包括分片头、索引、长度、偏移区间、词表和模板。此项检查无法发现权重内容发生等长改动，权重来源请按内部镜像记录确认。原始分词器文件字节不同，程序同时比较加载后的 token ID。教师读取学生生成时的同一串编号。每个模型的 15 个附加 MTP 参数不用于下一词预测。

- `5090x8` 下，前 4 卡每卡 8 个学生层，后 4 卡每卡 16 个教师层。每组首卡还有输入嵌入和视觉模块，末卡包括词表输出层。各自保留模型，两个阶段顺序执行。这是单进程模型分层，不是八份数据并行任务。
- `serial` 下，学生采样后释放，教师打分后释放，学生重新加载并更新。按分配到的 1 至 8 张卡分层。能设置该数量不代表显存有保证，尤其要核对 H20 的实际显存和占用。不要在两台服务器间拼卡。
- `CUDA_VISIBLE_DEVICES` 的顺序决定进程内逻辑编号。代码不自行寻找空卡，不启用 CPU 或磁盘卸载。默认使用 PyTorch SDPA。按镜像需要可单独验证 flash-linear-attention 的加速内核。原实验室环境有该包，CPU 测试仅走参考实现。不同内核可能影响概率误差或速度，正式运行时固定环境。

## 纯 OPD 如何更新

1. 非思考 9B 在原 P0 下自主调查。训练用温度 1、无 top-k 或 top-p 截断，每轮只允许一次工具调用。生成器保留原始输出 token ID 及其采样时对数概率。遇到工具结束标记当场停止，解析后的动作交给工具。
2. 冻结的 27B 按相同学生历史逐位计算学生实际选择的 token 的对数概率。不重套教师对话模板，不让教师重新示范。分块只作用于目标位置的词表投影，不截掉历史。
3. 对每个生成位置取固定差值 `A = log p27B − log p9B采样时`，最小化 `−mean(exp(log p9B当前 − log p9B采样时) × A)`。这是一次新采样对应一次更新的采样式反向 KL 估计。按批内目标 token 总数平均，只训练模型新生成的文本、工具调用和提交。历史提示、工具回执和框架补写内容只作条件。
4. 只更新语言模型完整注意力层 q/k/v/o 投影的 LoRA。示例为 rank 8、AdamW 学习率 2e-5、每批 2 题、梯度裁剪 1.0、词表投影块 16 个位置、最大回放误差 0.15。它们是先导候选参数。记录采样时的参数版本，不重放旧批次，不按正误筛选。没有参考轨迹、正确答案奖励、SDPO 反馈或 SMRC-SD 训练。
5. 同一批更新后保存 LoRA、优化器、进度和校验值。`CURRENT.json` 只在回读成功后切换。训练代码、模型配置、题目顺序或本地实验配置变化时停止续跑，避免混用结果。原始底座仍是恢复时必需的。

[采样实现](opd/sample.py) · [概率及损失](opd/core.py) · [硬件映射](opd/hardware.py) · [训练和评测](opd/pipeline.py) · [报告](opd/report.py)

## 比较口径与输出

固定文本工具、原始 P0、非思考、单轮最多一次工具调用、最多 15 轮调查与 2 轮收尾、每次输出最多 8192 token、完整前缀上限 245760 token、单题 1200 秒含 180 秒收尾预留。训练前后均用本地 9B 贪心解码，模型调用改用 Transformers。历史云端结果只作背景参照，正式比较以本机前后同条件测量为准。

### 训练信号怎么看

- 所有指标都在采样结束后统计。训练仍按每个生成 token 计算原始损失，没有新增奖励或过滤。每批的 `sampled_objective` 是采样得到的优化目标，可正可负。每步的题目、回执和生成长度都会变，不应要求它单调下降。
- `mean_abs_gap` 为批内 `|A|` 的 token 均值。`active_fraction` 为 `|A| ≥ 0.1` 的 token 占比。0.1 使用自然对数，等价于较大的概率至少是较小者的约 1.105 倍。这是展示阈值，不代表该 token 一定有益。并列展示 0.01 与 1 两个阈值下的占比，便于检查结论是否依赖某个阈值。`active_positive`、`active_negative` 分别计数 `A ≥ 0.1` 和 `A ≤ −0.1`。
- `grad_norm` 是裁剪前的梯度 L2 范数。`update_l2` 是一次 AdamW 更新前后所有可训练 LoRA 因子差值的整体 L2 范数。`update_rms` 为每个参数变化的均方根。`update_relative` 为变化量相对更新前因子范数的比例，分母为零时留空。它们只描述因子变化，不能直接表示合并后完整 9B 权重的变化。
- 同一条回复按实际生成的 token 编号切分。工具起始标记之前的文本归入 `text`。解析成功的 XML 调用及其内容按函数名分为调查工具 `tool` 和诊断提交 `submit`。独立结束标记记入 `stop`。无完整调用的自由文本和未构成调用的截断文本也记入 `text`。这里不能观测隐藏推理。分段不修改生成内容、工具回执或训练掩码。无此类 token 的节点留空，不记为零。
- 报告显示最初三步与最近三步的中位数。梯度、参数更新和分歧同时减弱时，先核对 token 数、动作组成和回放误差，再看 DEV 是否有进步。教师与学生趋同不等同于诊断能力提高。4 个 DEV 点只能展示趋势。
- 更新时遇到梯度恰好为零、非有限值、回放超限、参数未变化等错误会停止。检查该次 `train_*/failure.json` 和本地日志。失败批次没有提交，不会在曲线上伪造一个成功的更新点。其他阶段如采样或教师打分提前报错，请保留终端错误。

### 报告和恢复

`$WORK/formal/run.json` 保留配置和硬件。`CURRENT.json` 记录已提交的历史、检查点及统计文件摘要。每批的 `train_*/stats.json` 和 `sampled.json` 分别保留统计、原始前缀及生成内容、师生对数概率和分段。恢复只认已提交的记录，不会把中断目录当作新的一步。报告会标注当前训练步及最近完成配对的步数。冻结后 `FROZEN.json` 绑定该次运行、最终权重和历史清单，不能再续训。

评测每道题贪心跑两遍，只有 `p0_eval` 记录进入正式汇总。未有效提交按错误计，技术异常会停止并等待重试。每个节点核对题目、遍次、配置、权重和来源。配对 CSV 里的 `raw_before` 和 `raw_after` 相对于 `formal/evaluation/<split>/base-0` 和 `formal/evaluation/<split>/trained-<步数>`。全量 CSV 按每行的 `split` 定位。

- 故障题沿用原评分器。有效提交且组件、故障类型同时正确才算命中。`before_after` 为两侧命中次数。`fixed`、`lost` 为同题同遍改对、改错次数。`disagreement` 为两遍正确性不一致的题数。`by_repeat` 按遍次列出训练前、后的正确次数。
- 故障题的证据 ID 召回先按原评分器逐次计算。报告中的 `recall_mean` 沿用有效提交均值，`recall_n` 给出分母，无有效提交则均值留空。`recall_all` 把未提交记零再按全体运行数平均。85 道故障题都有参考证据 ID。召回并不证明证据与根因有因果联系。
- 两道健康题沿用历史 P0 单列规则。有效提交并明确选择 `component=none`、`type=none` 才通过。SCEN-001 的原始根因为空，不能直接使用该题的 `rc_correct`。有效却未通过与未有效提交分开统计。健康题不进入 170 次故障诊断的分母。
- 最终优先看 TEST 的同题同遍配对变化。既往全量基线分析已涉及 TEST，故只将它称为本轮训练留出集。最终全量分数包含训练题。不要将重复运行数当作独立样本数，或用 TEST 反复选模型。

运行 `bash scripts/run.sh report` 可以离线重建报告，无需 CUDA 或额外绘图库。完整评测节点的 JSON 与 CSV 存在 `$WORK/reports/step-<步数>/`。仅当有完整配对时才生成该组统计。完整实验的 14 张 SVG 在 `reports/figures/`，`overview.html` 自带图形，可以单文件拷走。

## 常见阻塞

| 现象 | 处理 |
| --- | --- |
| 404 或附件缺失 | 核对 [v1.0.0](https://github.com/Luwarmth/CUJBench-Distillation/releases/tag/v1.0.0) 的附件名称和下载路径。Git 克隆不会自动带出附件 |
| 包下载中断 | 使用已下载的工具附件离线恢复，或重用同一个工具缓存。校验失败时重新获取对应文件 |
| `missing/changed` 或 `taxonomy link` | 保留旧版，改用数据附件解到新目录。不要修改校验表绕过检查 |
| MCP 启动失败 | `mcp_python` 填虚拟环境中的 Python 路径，保留软链接。检查依赖、目录执行权限和回环端口 |
| 词表、模型类型或分片不兼容 | 核实具体版本、目录和模型量化类型。只回传缺文件名和脱敏错误 |
| GPU 探针不通过、OOM 或梯度异常 | 保留失败阶段、GPU 型号、可见编号、前缀长度和错误。先看驱动、设备、分层和内核，不能将探针失败视为通过 |
| 实验中断 | 只在同配置下重发对应命令。不要把半批的临时目录、先导或脚本动作合并进结果 |

环境巡检、CPU 模拟和实模验收的边界见 [VALIDATION.md](VALIDATION.md)。
