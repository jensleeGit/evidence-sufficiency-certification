# 证据充分性认证：代码

本目录是论文《证据充分性认证：面向多模态检索增强生成的选择性回答》的实验代码。方法对每条查询构造 2k+2 个证据子集视图，从答案分布轨迹中抽取判别间隔 μ 与单图一致率 α，合成为充分性分数，再用共形风险控制选出弃答阈值。

整条链路不含可训练参数。`train.py` 执行的是校准（5 折交叉拟合），不是梯度训练。

## 环境

```
pip install -r requirements.txt
```

实测环境为 Python 3.12.3、PyTorch 2.14.1、transformers 5.19.0、CUDA 13.2，单卡 RTX 4060 Ti 16 GB。框架图渲染需要 Playwright 与 Chromium（`playwright install chromium`）。

## 数据

两个数据集均为公开数据，按各自官方渠道获取：

- **MRAG-Bench**：Hugging Face 数据集 `mrag-bench/mrag-bench`，测试分片为 28 个 `test-*-of-000028.parquet`，合计 1353 条。下载后置于 `/home/jens/datasets/mrag/`，或在 `config.py` 中改写 `DATA_ROOT`。每条样本含查询图、问题、四个选项、标注证据图与检索返回的候选图，均为 parquet 内嵌字节。
- **Flickr30K**：Hugging Face 数据集 `nlphuji/flickr30k`，取官方 test 划分 1000 张图像，用于 CLIP 检索基线。`clip_retrieval.py` 直接从缓存中的 `flickr30k-images.zip` 流式读取，不落地解压。

## 运行

```
# 1. 生成答案分布探针（16 个视图/条，约 7.5 s/条，全量约 2.8 小时）
python probe_scores.py --out ../database/raw/probe_scores.jsonl

# 2. 全量统计与基线对比（AUC、风险—覆盖率曲线、消融、深度敏感性、显著性检验）
python analyze.py

# 3. 5 折交叉拟合并产出折外决策
python train.py

# 4. 以折外决策计算覆盖率、条件风险与 bootstrap 区间
python evaluate.py

# 5. 检索侧基线（CLIP ViT-B/32 与 ViT-L/14，Flickr30K 1000 图）
python clip_retrieval.py

# 6. 绘图
python make_figures.py      # 图 5、6、8、9、11~15、17、18
python make_figures2.py     # 图 7、10、16
python make_framework.py    # 图 1~4
```

第 1 步需要 GPU。若已有 `database/raw/probe_scores.jsonl`，第 2~6 步可在 CPU 上重跑。

## 文件

| 文件 | 用途 |
|---|---|
| `config.py` | 超参数与路径：k=5、δ=0.10、G=40、n_min=15、等权融合、5 折 |
| `probe_scores.py` | 对每条查询在 16 个子集视图上读 A/B/C/D 的 softmax，写 JSONL |
| `analyze.py` | 候选统计量计算、AUC、风险—覆盖率扫描、七种合成消融、深度敏感性、bootstrap 与配对检验 |
| `train.py` | 5 折交叉拟合的校准外壳，输出折外决策 `oof_decisions.npz` |
| `evaluate.py` | 由折外决策计算覆盖率、条件风险、AUC 与区间 |
| `losses.py` | 式 (4)(5)(16) 的三个风险量：条件风险、选择性代价、全样本误分类率 |
| `clip_retrieval.py` | Flickr30K 上 CLIP 双向 R@1/5/10 与中位排名 |
| `pseudocode.md` | 算法 1~3 与交叉拟合外壳，步骤号与 `model/main_model.py` 注释对应 |
| `model/subset_family.py` | 子集族构造，式 (6)，含 k+2 裁剪版 |
| `model/sufficiency.py` | μ、α、ρ、KL、对照量与标准化、合成、logistic 映射，式 (8)–(14)(22)(23) |
| `model/conformal.py` | Clopper-Pearson 上界、阈值选择、并界、决策与风险，式 (15)–(20) |
| `model/encoders.py` | 从最后位置 logits 取候选项分布，式 (1) |
| `model/main_model.py` | 整体流程：轨迹 → 统计量 → 分数 → 决策，与伪代码逐号对应 |
| `utils/data.py` | MRAG-Bench 分片加载、图像解码、提示构造、探针 JSONL 读取 |
| `utils/metrics.py` | AUC、Clopper-Pearson 区间、Recall@k、中位排名、bootstrap |
| `make_figures.py` / `make_figures2.py` | matplotlib 数据图，300 DPI，Noto Sans CJK |
| `md2tex.py` | paper.md → LaTeX（ctexart 双栏）的转换器，用于核实实际页数 |
| `assemble.py` | 把 chapters/ 与 appendix/ 拼成 paper.md |
| `make_framework.py` | HTML+CSS+Playwright 渲染的框架图与机理图 |

## 复现口径

- 答案取模型最后一个位置对 A、B、C、D 四个词元的 softmax，不解析生成字符串。
- 每张图限制在 256×28×28 像素以内（约 220 视觉 token），使 12 个视图能装进 16 GB 显存。
- 全部数值来自 5 折交叉拟合：标准化参数与阈值只在校准折上估计，测试折只用于评测。
- 折划分使用 `config.SEED`，重复运行结果一致。
