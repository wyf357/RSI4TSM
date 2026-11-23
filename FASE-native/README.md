# FASE 原论文基线（独立复现）

这份代码按 [FASE 原论文](https://arxiv.org/html/2609.32689) 的记忆与在线排序方法实现，方便作为后续实验的基线。它是我们根据论文写的复现，**不是作者发布的官方源码，也不代表已复现论文表格结果**。

它独立于父目录项目运行，不导入原项目的 `agent` 包。原有跨 Dataset 版本压缩包保留。核心不要求 Dataset、family、Source/Target 等字段；数据源只需提供历史数值，之后再提供成熟的完整标签。

## 已实现的范围

| 组件 | 实现 |
|---|---|
| 历史统计 | 18 项特征，最多最近 15,360 点；缺失/不适用为 `null` |
| 记忆检索 | 论文 Eq. (1)：特征尺度归一化、`z/(1+z)`、组内与组间分别平均 |
| 记忆维护 | Recent=100、Long-term=900、Top-k=10；按 Eq. (2) 更新 retention 和晋升 |
| 排序器 | PyTorch MLP，最近 `8H` 数值加 mask，`16H → 2048 → 128 → M`，ReLU |
| 排序学习 | Eq. (3) 成对加权排序损失，AdamW；FIFO=3000 |
| 训练节奏 | 100 个完整反馈后训练 10 epochs；以后每新增 25 个训练 25 batches，batch=256 |
| 控制器 | 通用兼容 chat API 的 LLM 选择器，以及明确标为诊断用途的确定性选择器 |
| 数值工具接口 | 本地统计工具；MCP `forecast` 接口；可以自行传入 callable 后端 |
| 反馈与评分 | 完整 H 点成熟检查；MAE/RMSE/MASE、九分位 CRPS 近似与 WQL |
| 运行协议 | 一个配置一个新 Agent；同配置跨 series 共享经验，按 series-major 顺序处理 |

`M` 是实际候选工具数；论文完整工具池为 6。原论文每个 configuration 对应固定的数据集、频率和预测长度。**原论文也使用 Dataset**，这里去掉的是跨 Dataset 经验继承、Source→Target 角色、迁移门控、family 过滤，以及将不同 H 重采样到固定输入长度的扩展。换配置应重新创建 Agent。

本轮实现针对单目标数值预测。历史协变量可以计算统计特征，但 MCP 接口不向 TSFM 传递协变量；论文里 TiRex/Toto 的协变量工具能力需要另外扩展后端。多变量数据可拆成多个单变量 series。

## 先运行本地演示

在解压后的 `FASE-native` 目录运行。核心支持 Python 3.9+；如需 MCP v2，请使用 Python 3.11+。建议单独环境，已有合适的 PyTorch 环境也可以直接使用。

Linux 示例：

```bash
cd FASE-native
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m fase demo --output runs/demo.jsonl
```

`demo` 不需要下载 TSFM 权重或填写 API。它使用 Seasonal Naive、Last Value、Linear Trend，确定性控制器，以及缩小的 MLP/训练参数，处理两条合成序列的 32 个实例。输出首行记录这些参数与 `diagnostic=true`。这只能验证算法流程，不能作为论文实验结果。

读取附带的数字示例，保留原论文的 MLP 和训练参数：

```bash
python -m fase run \
  --input examples/records.jsonl \
  --horizon 4 --freq D --seasonal-period 7 \
  --backend local --controller deterministic \
  --models seasonal_naive,last_value,linear_trend \
  --output runs/example.jsonl
```

这个文件只有 4 个实例，因此未到 100 个反馈的排序器训练门槛。已有输出文件会被拒绝覆盖，重跑时换一个输出文件名。

## 在自己的代码中使用

```python
import asyncio
from fase import FASEAgent
from fase.backends import LocalBackend
from fase.selectors import deterministic_selector

async def main():
    # 这个对象只对应一个固定 H/freq/season 的配置。
    agent = FASEAgent(
        horizon=3,
        freq="D",
        seasonal_period=7,
        model_ids=("seasonal_naive", "last_value", "linear_trend"),
        backend=LocalBackend(),
        selector=deterministic_selector,
    )
    history = [1, 2, 3, 4, 5, 6, 7] * 2
    prediction = await agent.predict(history, series_id="s0", origin=14)
    print(prediction["selected_model"], prediction["forecast"]["point"])

    # 实际部署必须等这三个时间点真的过去；回放器才可以从文件中取标签。
    feedback = agent.feedback(
        prediction["run_id"], [1, 2, 3], observed_until=17
    )
    print(feedback["selected_metrics"])

asyncio.run(main())
```

核心的数据流是：

```text
可见历史 ──→ 18统计特征 ──→ 从已完成案例检索 ───┐
        └─→ 最近8H + mask ──→ 在线排序器 ───────┤
                                              ↓
                           LLM 选择一个工具（看不到当前候选预测）
                                              ↓
                           所有候选先预测，保存各自结果
                                              ↓
                           完整H点真实值成熟后计算各工具误差
                                              ↓
                           更新记忆 retention、插入案例、按节奏训练排序器
```

`predict` 不接受 `actual`；一个实例完成反馈后才可发起下一个。`observed_until` 是该 series 已观测到的结束索引，必须至少为 `origin + H`。每条 series 有自己的时钟，不能用其他 series 的索引替代。调用方负责保证传入的历史在该时刻确实可见。

## 接入真实 LLM 和 TSFM

LLM 选择模型；TSFM 计算预测数值。二者配置分开。只需要 MCP 模型服务，不需要启动原项目的 8000 端口 Agent 服务。

```bash
python -m pip install -e '.[mcp]'
export FASE_LLM_BASE_URL='https://your-provider.example/v1'
export FASE_LLM_API_KEY='your-key'
export FASE_LLM_MODEL='your-controller-model'
```

不会自动读取父目录 `.env`，避免与原项目的 `LLM_*` 配置混用。上述三项必须填入自己的服务配置；URL 包含 `/v1` 等服务路径，程序在其后请求 `/chat/completions`。

```bash
python -m fase run \
  --input your_configuration.jsonl \
  --horizon 24 --freq H --seasonal-period 24 \
  --backend mcp --controller llm \
  --mcp-url http://127.0.0.1:8765/mcp \
  --models seasonal_naive,chronos2,timesfm2_5,moirai2,tirex2,toto2 \
  --output runs/your_configuration.jsonl
```

这里是工具接口的完整池示例，**服务器必须实际实现这五个 TSFM**。`seasonal_naive` 在本地运行，保持评估配置指定的季节周期。其分位数是明确标为 `empirical_residual_demo` 的经验残差估计；正式复现概率结果时也需换成对齐论文评估器的基线实现。

当前父目录 P0 模型服务仅注册 Chronos-2、TimesFM 3、Seasonal Naive；它限制 `H<=64`、历史长度 `<=8192`，且主要返回 q10/q90。它不能直接完成论文的完整模型池与长预测实验。TimesFM 3 也不是论文的 TimesFM 2.5，代码不会静默替换。可以明确选择 `--models seasonal_naive,chronos2` 测试两工具子集，但须在实验中标明候选池变化。

API 接入使用可调用对象，不绑任何一个模型库：

```python
async def my_backend(model, history, horizon, freq="D", seasonal_period=1):
    # 调用冻结的 TSFM；只使用这里的可见 history。
    # 每个数组长度为 horizon；没有的分位数不填写。
    return {"point": [...], "quantiles": {"0.1": [...], "0.2": [...], "0.9": [...]}}
```

上面省略的数值需要真实模型输出，不是可以直接运行的预测器。完整九分位需要从 0.1 到 0.9 全部提供；只有 q10/q90 时，点指标仍可用，`wql` 和 `crps_quantile` 返回 `null`。不会从两条边界线插值来冒充完整概率输出。

LLM 默认温度 0.1、top-p 1。论文使用的控制器及 reasoning 配置需自行对齐；不同服务的 reasoning 参数有差异，可在 Python 中使用 `LLMSelector(..., extra_body={...})` 明确传入。默认提示词是本实现写的精简模板，包含特征说明、模型卡、检索案例和排序；没有宣称逐字复制作者的全部 prompt。

## 输入、输出与边界约定

一个 JSONL 文件只对应一个配置，每行一个预测实例：

```json
{"series_id":"s0","origin":4,"history":[1,2,3,4],"actual":[5,6],"instance_id":"s0:4"}
```

上例需使用 `--horizon 2`。`origin` 默认为历史长度；传入截断的历史时可以显式指定原序列中的索引。缺失值写 `null`。可选的 `covariates` 为 `[历史长度, 协变量数]`，禁止包含未来行。重复 ID、配置混合、非 series-major 顺序、相互重叠的标签窗口都会被拒绝。

换成 GIFT-Eval 时，在数据适配层按官方测试窗口导出该格式：同一 series 的窗口按时间排列，然后是下一条 series，配置内共享一个 Agent；换数据集/频率/term 时启动新运行。不要把前一配置的状态传给后一配置。核心无需修改，也不需要额外 Source 训练阶段。本实现不负责下载 GIFT-Eval，也没有预装所有 TSFM 权重。

输出 JSONL 首行为配置 manifest，后续为逐实例预测和评分，记录原始选择、fallback、候选错误、检索 IDs、排序、每个工具指标及训练次数。

论文未完全规定的实现细节，这里统一如下：

- 统计尺度用总体标准差；零尺度时，相同特征距离 0、不同为 1；没有共同可用特征时距离 1。距离分组采用附录 E 的 8 组结构。
- 短于 `8H` 的历史左补 0；缺失归一化数值为 0、mask=0；常数历史数值编码为 0，但已观测点 mask=1。特征估计器的具体约定见 `fase/features.py` 模块说明。
- 距离并列按池中顺序稳定排序。长期池 retention 并列保留已有条目；recent 中最旧条目与长期最小 retention 竞争。
- 排序与记忆中的点损失用 MAE。同一实例上 MAE 与 MASE 的正比例关系保证排名和 Eq. (3) 的相对权重相同；MASE 分母为 0 时单独报告 `null`。
- 单个候选失败时记录错误；被选工具失败则尝试已成功的 Seasonal Naive。该案例仍评分，但只在全部候选成功时更新记忆和排序器，避免把缺失误差当作好成绩。
- 完整区间已成熟但其中有缺失标签时，只评分已观测点；整个标签全缺失时跳过学习。误差全相等的 batch 不执行优化，不把随机初始化的排序作为已学习策略。
- `crps_quantile` 是九分位的未归一化 CRPS 近似；`wql` 另除以标签绝对值总量。不是论文跨配置几何平均的最终成绩，CLI 汇总的 `mean_selected_mae` 也只是当前配置的逐实例算术均值。

## 文件与验证

```text
fase/features.py   历史统计
fase/memory.py     检索、retention 和两级记忆池
fase/policy.py     原生 PyTorch 在线排序器
fase/engine.py     选择、预测、成熟反馈和更新
fase/metrics.py    点指标、九分位指标
fase/selectors.py  LLM 与诊断控制器
fase/backends.py   本地工具与 MCP 后端
fase/runner.py     JSONL 回放和演示
tests/            公式、学习节奏、隔离与时间顺序测试
```

运行测试：

```bash
python -m pip install -e '.[test]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD` 用于隔离本机安装的第三方 pytest 插件；`-B` 禁用字节码缓存，避免受保护环境中的缓存写入问题。Windows PowerShell 中先设置 `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'`，再运行 `python -B -m pytest -q`。

本机验证环境为 Python 3.9.13、NumPy 1.26.4、PyTorch 2.8.0+cpu、pytest 7.1.2；54 项测试通过。本地演示完成 32/32 实例、8 次训练、16 个优化步骤，候选工具报错为 0。真实模型权重、GPU 推理、LLM API 和完整 GIFT-Eval 实验需要在对应服务器进一步验证。
