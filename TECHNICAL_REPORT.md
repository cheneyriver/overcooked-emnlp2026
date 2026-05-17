# ProAgent 技术报告（项目目标与复现指南）

## 1. 项目在做什么

`ProAgent` 是一个基于大语言模型（LLM）的双人协作智能体实验框架，运行在 Overcooked 多智能体合作环境上。核心目标是让其中一个 agent（`ProAgent`）通过 LLM 执行“中层技能规划 + 失败解释 + 再规划”，并与传统基线方法进行对比评估。

项目支持的对比算法包括：

- `Greedy`
- `Random`
- `BC`
- `SP`
- `PBT`
- `FCP`
- `MEP`
- `COLE`

论文背景见仓库根目录 `README.md` 中给出的 AAAI 2024 引用信息。

---

## 2. 代码结构与模块职责

核心结构如下：

- `README.md`：项目说明、安装与运行示例、常见问题
- `environment.yaml` / `requirements.txt`：依赖环境（Python 3.7 + TF1）
- `src/main.py`：单次实验主入口
- `src/utils.py`：算法构建、模型加载、布局名映射
- `src/proagent/proagent.py`：ProAgent 主逻辑（planner/explainer/controller）
- `src/proagent/modules.py`：OpenAI API 调用封装
- `src/prompts/`：不同布局与不同 prompt level 的模板
- `src/run.py`：批量实验脚本（当前版本有参数不一致问题，见“风险”）
- `lib/overcooked_ai`：Overcooked 环境子库
- `lib/stable-baselines`：主要用于 BC/GAIL 支持

---

## 3. 技术流程（ProAgent 机制）

ProAgent 在每个时间步的大致流程：

1. 将环境状态转为文本 prompt（玩家状态、锅状态、场景信息）
2. 调用 Planner（LLM）生成中层动作（如 `pickup_onion`、`deliver_soup`、`wait(k)`）
3. 对 LLM 输出做 parser 归一化与动作抽取
4. 对当前中层动作执行可行性校验
5. 若失败，调用 Explainer 生成失败原因并反馈给 Planner 进行重规划
6. 将中层动作映射为底层控制动作（路径规划/动作执行）
7. 统计奖励并输出结果 JSON

---

## 4. 复现前提与环境约束

该项目依赖较老版本组件，建议严格对齐：

- Python: `3.7.x`
- TensorFlow: `1.13.1`
- OpenAI SDK: `0.27.8`
- `mpi4py`: `3.1.4`

额外注意：

- 默认 CPU 运行（代码内设置了 `CUDA_VISIBLE_DEVICES=-1`）
- 需联网访问 OpenAI API（README 中提到可能需要 VPN/稳定网络）
- 学习型 baseline（COLE/FCP/MEP/PBT/SP/BC）需要额外下载模型权重

---

## 5. 可执行复现步骤

### Step A: 创建 Conda 环境

```bash
cd /hpc2hdd/home/jchen873/ProAgent
conda env create --file environment.yaml
conda activate proagent
```

### Step B: 安装本地子库

```bash
pip install -e ./lib/overcooked_ai
pip install -e ./lib/stable-baselines
```

### Step C: 配置 OpenAI Key

在 `src` 目录下创建 `openai_key.txt`，每行一个 key，避免空行：

```bash
cd /hpc2hdd/home/jchen873/ProAgent/src
echo "YOUR_OPENAI_API_KEY" > openai_key.txt
```

### Step D: 准备 baseline 模型（可选）

若运行 `BC/SP/PBT/FCP/MEP/COLE`，请先下载 README 提供的模型并按结构放置到：

- `models/<layout_old_name>/<ALG>/...`

布局映射定义在 `src/utils.py`（例如 `cramped_room -> simple`）。

### Step E: 运行最小示例（不依赖外部模型）

```bash
cd /hpc2hdd/home/jchen873/ProAgent/src
python main.py --layout cramped_room --p0 Greedy --p1 Greedy --horizon 20 --episode 1
```

### Step F: 运行 ProAgent 示例（需 API Key）

```bash
cd /hpc2hdd/home/jchen873/ProAgent/src
python main.py --layout coordination_ring --p0 ProAgent --p1 Greedy --horizon 400 --episode 1 --gpt_model gpt-3.5-turbo-0301 --prompt_level l2-ap --retrival_method recent_k --K 1
```

---

## 6. 输出结果与成功判定

默认 `--save True` 会保存结果 JSON，包含：

- `input`：实验参数
- `raw_results`：每个 episode 总回报
- `mean_result`：平均得分

控制台会打印每步动作与累计分，实验结束会输出总耗时与结果摘要。

---

## 7. 当前已知风险与注意项

1. `src/run.py` 与 `src/main.py` 参数不一致：`run.py` 使用了 `--gptmodel`，而 `main.py` 实际参数是 `--gpt_model`。
2. `run.py` 中算法名使用 `GPT`，而主程序接受的是 `ProAgent`。
3. 默认推荐的 GPT 历史模型（如 `gpt-3.5-turbo-0301`）在当前账号上可能不可用，必要时需调整为可用模型并做代码兼容。
4. 仓库默认没有 `models/` 权重目录，运行学习型 baseline 前必须先下载模型。

---

## 8. 一句话总结

`ProAgent` 是一个在 Overcooked 协作任务中，使用 LLM 进行中层技能规划与失败反馈再规划，并与经典协作基线比较性能的研究复现实验项目。

