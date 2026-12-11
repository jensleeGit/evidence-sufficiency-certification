"""校准备流程：5 折交叉拟合，每折在校准折上定阈值，在测试折上产出折外决策。

方法没有可训练参数，本脚本承担的是「校准」职责：
  1. 读探针记录，抽出每条查询的 μ、α 与各基线统计量；
  2. 对每一折：只用其余四折估计标准化参数与阈值；
  3. 在该折上产出逐样本的作答决策与正确标记，落盘供 evaluate.py 使用。

产物：database/results/oof_decisions.npz（out-of-fold 决策）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
from model.main_model import EvidenceSufficiencyCertifier
from utils.data import load_probe_frame


def build_features(df: pd.DataFrame, k: int = CFG.K) -> list:
    """逐条轨迹抽统计量。字段与 model/main_model.py 的 view_scores 一致。"""
    cert = EvidenceSufficiencyCertifier(k=k)
    return [cert.view_scores(r['probs']) for _, r in df.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', default=CFG.PROBE_JSONL)
    ap.add_argument('--alpha', type=float, default=CFG.ALPHA_MAIN)
    ap.add_argument('--folds', type=int, default=CFG.FOLDS)
    ap.add_argument('--seed', type=int, default=CFG.SEED)
    ap.add_argument('--out', default=os.path.join(CFG.RESULTS_DIR, 'oof_decisions.npz'))
    a = ap.parse_args()

    df = load_probe_frame(a.probe)
    feats = build_features(df)
    y = df['answer_index'].values.astype(int)
    correct = np.array([int(f['yhat'] == t) for f, t in zip(feats, y)])
    print(f'n = {len(df)}  全答案准确率 = {correct.mean():.4f}', flush=True)

    # 折划分：固定随机种子，保证与复现脚本一致
    rng = np.random.default_rng(a.seed)
    fold = np.zeros(len(df), dtype=int)
    for i, p in enumerate(rng.permutation(len(df))):
        fold[p] = i % a.folds

    ans = np.zeros(len(df), dtype=int)
    score = np.zeros(len(df), dtype=float)
    taus = []
    for f in range(a.folds):
        cal = np.where(fold != f)[0]
        te = np.where(fold == f)[0]
        cert = EvidenceSufficiencyCertifier(
            k=CFG.K, delta=CFG.DELTA, grid=CFG.GRID, n_min=CFG.N_MIN,
            w_mu=CFG.W_MU, w_agr=CFG.W_AGR)
        cert.calibrate([feats[i] for i in cal], correct[cal], a.alpha)
        s = cert.score([feats[i] for i in te])
        score[te] = s
        ans[te] = (s >= cert.tau) if cert.tau is not None else 0
        taus.append(np.nan if cert.tau is None else cert.tau)
        print(f'fold {f}: cal={len(cal)} te={len(te)} tau={taus[-1]} '
              f'cov={ans[te].mean():.4f}', flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, ans=ans, cor=correct, score=score,
             idx=df['idx'].values.astype(int), fold=fold,
             tau=np.asarray(taus, dtype=float), alpha=a.alpha)
    print('写出', a.out)


if __name__ == '__main__':
    main()
