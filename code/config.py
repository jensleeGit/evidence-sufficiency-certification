"""超参数与路径配置。默认值与第 4 章实验设置完全一致。"""
import os

# 论文根目录：code/ 的上一级。所有相对路径以此为基准，从任意工作目录运行均可。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- 子集族
K = 5                     # 检索深度：前 K 张图进入证据集合 S
N_VIEWS = 2 * K + 2       # 空集 + 全集 + K 个留一 + K 个单图 = 12

# ---------------------------------------------------------------- 融合
W_MU = 0.5                # 式 (13) 中 μ 的权重
W_AGR = 0.5               # 式 (13) 中 α 的权重（等权）

# ---------------------------------------------------------------- 共形
DELTA = 0.10              # 风险保证的违背概率上界
GRID = 40                 # 候选阈值网格：校准分数的 G 个等分位点
N_MIN = 15                # 作答集最小样本量
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
ALPHA_MAIN = 0.40         # 主结果与绘图使用的风险水平

# ---------------------------------------------------------------- 交叉拟合
FOLDS = 5
SEED = 0

# ---------------------------------------------------------------- 模型
MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
MAX_PIXELS = 256 * 28 * 28   # 单图像素上限（约 224×224），约 220 视觉 token
DTYPE = 'bfloat16'
BATCH_VIEWS = 2              # 每次前向并行送入的视图数

# ---------------------------------------------------------------- 数据
DATA_ROOT = os.environ.get('MRAG_DATA_ROOT', 'datasets/mrag')
SHARD_GLOB = 'test-*-of-000028.parquet'
PROBE_JSONL = os.path.join(ROOT, 'database/raw/probe_scores.jsonl')
RESULTS_DIR = os.path.join(ROOT, 'database/results')

# ---------------------------------------------------------------- 检索基线
CLIP_MODELS = ['openai/clip-vit-base-patch32', 'openai/clip-vit-large-patch14']
FLICKR_TEST_SUBSET = 1000
