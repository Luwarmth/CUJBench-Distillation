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
export WORK="$HOME/cujbench-opd-01"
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

## 5. 正式训练与配对评测

先跑同一台机器上的原始 9B。再从原始权重开始训练。先导测得的每题耗时决定能做多大，优先留出完整 DEV 和健康题评测时间。

```bash
bash scripts/run.sh before
bash scripts/run.sh train 16
# 下面两个续训档位按时间选择，数字是累计题数。
bash scripts/run.sh train 32
bash scripts/run.sh train 51
bash scripts/run.sh after
```

- 第 16、32、51 题分别对应默认 8、16、26 步。只做小规模时，跑到选定档位直接执行 `after`。以完整检查点和可用时间确定版本，不依据 DEV 分数选最好的一档。
- 同一配置中断后重发该阶段命令。训练只认 `CURRENT.json` 中校验通过的检查点，未完成的一批会重新采样。评测只复用同一配置、同一权重的已完成记录。
- `after` 评测最新检查点并生成 `$WORK/reports/step-*/` 下的 `dev.json`、`dev.csv`、`healthy.json`、`healthy.csv`。已有完整评测时可单独执行 `bash scripts/run.sh report`。
- `before_after.correct` 依次是训练前后根因分类命中次数。DEV 每侧 17 题各 2 遍，共 34 次，另有 2 道健康题各 2 遍。`fixed` 和 `lost` 表示同题同遍改对、改错次数。`disagreement` 是两遍正确性不一致的题数。未有效提交计错，健康题有效但报错与未提交分列。
- 本入口默认不跑 TEST。冻结配置后才可手动使用 `python -m opd.pipeline evaluate --config "$WORK/formal.json" --variant base --split test --frozen`，再把 `base` 换成 `trained` 运行一次。报告生成见[工程说明](MATERIALS.md)。

## 反馈内容

先反馈机器型号及分配张数、CPU 结果、长短探针是否通过、每卡峰值显存和先导两步耗时。正式跑完回传脱敏报告及失败摘要。原始调查轨迹、权重、实际路径配置和评测真值只保存在受控目录。代码实现和研究口径见[工程说明](MATERIALS.md)。
