# CUJBench · 27B → 9B 纯 OPD

用冻结的 Qwen3.8-27B BF16 给 Qwen3.5-9B 自己生成的调查动作逐 token 打分，更新 9B 的 LoRA。最终检验 9B 在原始 P0、非思考、无教师辅助下的独立诊断表现。

**接手时先做第 1 至 3 节，全程不用 GPU。** 已用 Linux CPU 验证独立数据包、原版工具、随机小模型和恢复流程。真实 9B 与 27B 的多卡训练尚待目标机器验收。请先跑先导，再决定正式规模。[验证记录](VALIDATION.md)列出已通过和待确认的项目。

| 你手上有哪些资源 | 使用方式 |
| --- | --- |
| 一台获配 8 张 32 GB RTX 5090 的机器 | 默认 `5090x8`，逻辑卡 0–3 常驻学生，4–7 常驻教师。一个进程按顺序采样、评分、更新 |
| H20，已知获配张数 | 准备时用 `--profile serial --gpu-count N`，N 据实填写。各阶段分时使用同一组卡 |
| 八卡常驻遇到显存不足 | 换新工作目录，用 `--profile serial --gpu-count 8` 重做探针。不要截掉历史或减少工具预算 |
| 只有聊天接口 | 需要另挂载两个完整模型目录。代码在本机给指定的学生 token 评分，不请求推理服务 |

## 1. 下载源码、两个材料包和校验文件

源码和 [v1.0.0 附件](https://github.com/Luwarmth/CUJBench-Distillation/releases/tag/v1.0.0)均可免登录下载。Git 克隆只会取得源码。以下命令适用于 Linux x86_64 和 Bash，会另外下载并校验材料包。工作区放在代码目录外，请替换成自己的模型路径。

```bash
umask 077
git clone https://github.com/Luwarmth/CUJBench-Distillation.git
cd CUJBench-Distillation
export WORK="$HOME/cujbench-opd-monitored"
export STUDENT=/models/Qwen3.5-9B
export TEACHER=/models/Qwen3.8-27B
mkdir -p "$WORK"
(
  set -e
  cd "$WORK"
  base=https://github.com/Luwarmth/CUJBench-Distillation/releases/download/v1.0.0
  for file in CUJBench-text-P0-87.tar.gz CUJBench-tools-linux-x64.tar SHA256SUMS.txt
  do
    curl -fL --retry 3 "$base/$file" -o "$file"
  done
  sha256sum -c SHA256SUMS.txt
)
```

也可以用浏览器下载[源码 ZIP](https://github.com/Luwarmth/CUJBench-Distillation/archive/refs/heads/main.zip) 和 [Release 中的三个附件](https://github.com/Luwarmth/CUJBench-Distillation/releases/tag/v1.0.0)。解压源码并进入源码目录，按上面示例设置三个环境变量。把三个附件原样放到 `$WORK`，执行 `(cd "$WORK" && sha256sum -c SHA256SUMS.txt)`。两个材料包都显示 `OK` 后再继续。

## 2. 准备 Python 和配置

使用两个 Python 3.11 环境，避免两边的 tokenizers 版本冲突。可直接复用匹配环境。新建时，下面用 [PyTorch 官方提供的 CUDA 12.8 构建](https://pytorch.org/get-started/previous-versions/)举例。先确认驱动和镜像支持该构建。已有匹配的 GPU 版 Torch 时不用覆盖。Python 包可从项目内部镜像安装。工具附件只包含 Node、Codex 和百炼 CLI 及其依赖。

```bash
python3.11 -m venv "$WORK/mcp-env"
export MCP_PYTHON="$WORK/mcp-env/bin/python"
"$MCP_PYTHON" -m pip install -r requirements-mcp.txt
"$MCP_PYTHON" -m pip check

python3.11 -m venv "$WORK/train-env"
source "$WORK/train-env/bin/activate"
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

以下命令会校验并解开附件、生成 `pilot.json` 和 `formal.json`。如果用 H20，在命令末尾追加 `--profile serial --gpu-count N`。仅指定本次分到的同一台机器上的卡数。两套配置的输出目录相互独立。换机器、模型或配置时用新目录。

```bash
python -m opd.prepare --work "$WORK" --student "$STUDENT" --teacher "$TEACHER" \
  --mcp-python "$MCP_PYTHON" --offline
python -m opd.hardware "$WORK/pilot.json"
```

已有数据、缺少附件、使用现有工具环境时见[材料与安装说明](MATERIALS.md)。不需要历史 SDPO 工程或其他同学的服务。换终端后先回到源码根目录，重新设置 `WORK` 并激活训练环境。

## 3. CPU 验收

```bash
bash scripts/run.sh cpu
```

应看到单测 OK、CPU smoke passed、Synthetic P0 check passed、模拟梯度检查及最终 `ok: true`。脚本只给子进程隐藏 GPU。脚本动作会读取两份真实工具回执并提交一次，记录标为 `synthetic_check`，永远不计分。缺权重时最后的检查会列出缺件并返回非零，先解决再进入下一步。

## 4. 获得 GPU 后逐步验收

保留调度器分配的 `CUDA_VISIBLE_DEVICES`。若独占整台八卡机且调度器没有设置，才手动执行 `export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`。不得同时启动多份脚本。每条命令完成后先看输出，再运行下一条。

```bash
bash scripts/run.sh gpu 64
bash scripts/run.sh gpu 4096
bash scripts/run.sh gpu 16384
bash scripts/run.sh gpu 45660
```

每次测试 BF16 运算、设备间拷贝，再分别加载教师和学生。检查重复打分、改变分块、缩短未来内容、独立前向时的最大误差及峰值显存。长探针同时检查一条包含真实工具回执的原样历史。定长部分是模拟压力测试，45,660 来自历史 TRAIN 前缀观测值，不能保证更长输入也能容纳。

```bash
bash scripts/run.sh pilot
```

先导以初始 9B 调查 2 道 TRAIN，更新并退出，再由另一个进程恢复到累计 4 题。检查 `$WORK/pilot/CURRENT.json` 步数为 2，`train_*/stats.json` 的 `source_step` 分别为 0 和 1，梯度有限非零、回放误差未超阈值。抽查 `sampled.json` 与真实请求、回执、结束标记对应。先导结果不带入正式训练。若 OOM、概率异常、解析失败或频繁超时，保留现场，按[排障说明](MATERIALS.md)定位。

## 5. 正式训练与中间评测

**请使用 main 分支的最新源码。** v1.0.0 的三个附件继续使用。该标签附带的旧源码没有自动中间评测。已用旧版生成过先导或正式检查点时，请保留原目录并用新 `WORK` 重新准备。只需重用材料和环境，不能沿用旧训练状态。

先导通过后，在同一台机器、同一组 GPU 上使用第 2 节准备的 `formal.json`。正式实验从原始 9B 开始，默认每批 2 题，最后一批 1 题。原始 P0、非思考、每轮最多一次工具调用。中间评测不会把答案、得分或轨迹传给训练。

```bash
# 资源允许时，先把原始 9B 的 TRAIN、DEV 和健康题都评完。
bash scripts/run.sh before
# 正式训练。自动评测第 0、8、16、26 步，已有合格记录会复用。
bash scripts/run.sh study
```

时间有限可以直接执行 `study`。它一定会先在 DEV 和健康题上测原始 9B。原始 9B 的 TRAIN 对照会延后到最终验收，用未经更新的同一底座补齐。两种顺序的总运行数相同。

| 训练进度 | 已更新步数 | 自动评测 | 报告 |
| --- | ---: | --- | --- |
| 原始 9B | 0 | DEV 17 题和健康 2 题，各 2 遍 | `reports/overview.html` 的第一个点 |
| 累计 16 题 | 8 | 相同 38 次 | `reports/step-8/` |
| 累计 32 题 | 16 | 相同 38 次 | `reports/step-16/` |
| 累计 51 题 | 26 | 相同 38 次 | `reports/step-26/` |

- 可以先执行 `bash scripts/run.sh study 16`，再执行 `bash scripts/run.sh study 32`、`bash scripts/run.sh study 51`。参数是累计题数。分段与整段使用相同的评测节点。中途因时间不足只能报告已完成的 DEV 结果，不把小规模实验写成最终 TEST。
- 中断时在同一工作目录重发原命令。恢复会检查训练历史、配置、模型和已完成评测。某个节点缺评测时会读取那个节点的权重补齐。未完成的一批重新采样，未完成的一题重新调查。不要同时运行多份脚本。
- 保留全部检查点和原始记录。实时查看 `$WORK/reports/overview.html`，每次成功更新及每次完整评测后会刷新。若正在跑下一阶段，表中注明最近完成评测的步数。
- 兼容旧命令 `train 16/32/51`，现在会自动执行对应的 `study`。到达节点后无需再执行 `after`。请勿用先导的底层 `opd.pipeline train` 命令替代正式流程。

## 6. 冻结最终版本并验收

本轮以完成 51 题训练的第 26 步作为最终模型。请检查 4 个 DEV 与健康题节点完整、无技术异常后再执行。**首次执行会冻结该工作目录，之后不能在该目录追加训练。** 不根据 DEV 或 TEST 成绩更换最终步数。

```bash
bash scripts/run.sh finalize
```

1. 校验完整训练历史与 4 个评测节点，记录 `$WORK/formal/FROZEN.json`。
2. 先测原始 9B 与第 26 步 9B 的 TEST，每侧 17 题各 2 遍。此时已输出 TEST 配对结果，即使后面被打断也能查看。
3. 独立评测两版模型的 TRAIN，每侧 51 题各 2 遍，已有基线则复用。合并同一权重下的 TRAIN、DEV、TEST，得到 85 道故障题、每版 170 次。另列 2 道健康题、每版 4 次。不再重复跑一遍全量。
4. 完整流程共 **424 次正式评测**，即 4 × 38 + 2 × 34 + 2 × 102。另有 51 道训练调查。先导、压力探针和技术重试不计入这些数字。两遍贪心解码用于核对稳定性，不能当成两倍独立题。

冻结后如遇中断，直接重跑 `finalize`。只需离线重新生成已有报告时，停止其他写入进程，在同一环境执行 `bash scripts/run.sh report`，不加载模型或启动评测。

## 7. 查看和回传结果

所有报告都在 `$WORK/reports/`，无需安装绘图库或联网。

| 文件 | 用途 |
| --- | --- |
| `overview.html` | 双击即可查看的离线报告，含正确率、改对改错、健康控制、训练曲线和动作分段 |
| `figures/*.svg` | 完整时 14 张可单独放进汇报的矢量图 |
| `training.csv` | 每次成功更新一行，包括师生分歧、梯度、参数变化、分段计数及耗时 |
| `validation.csv` | 原始 9B 及三个训练节点的 DEV 与健康题表现 |
| `summary.json` | 查看 `step`、`comparison_step`、`pending_steps`、`frozen` 和 `complete`。完整验收应为 26、26、空列表、true、true |
| `step-*/` | 各节点与原始 9B 的配对 JSON 和逐题 CSV。最终目录含 `test`、`train`、`dev`、`healthy` 及 `all_faults` |

主要结论看 TEST。全部故障题含 51 道训练题，仅作补充。健康题误报与未有效提交分列。请结合 DEV 和训练信号解释收敛情况。指标、比较范围和中断处理见[材料与实验口径](MATERIALS.md)。

## 反馈内容

先反馈机器型号及分配张数、CPU 结果、长短探针是否通过、每卡峰值显存和先导两步耗时。正式阶段请回传 `overview.html`、`training.csv`、`validation.csv` 和 `summary.json`。如有异常，补充阶段、步数和脱敏错误摘要。逐题 CSV 含场景编号和相对路径，按项目需要单独传递。原始调查轨迹、权重及实际路径配置保留在运行环境。
