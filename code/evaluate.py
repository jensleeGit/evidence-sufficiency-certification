"""评测：覆盖率、条件风险、AUC、bootstrap 区间与配对检验。

输入 train.py 产出的 oof_decisions.npz；输出与第 4 章表格同口径的 CSV。
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
from utils.metrics import auc, bootstrap_ci


def bootstrap_cov(answered: np.ndarray, reps: int = 2000, seed: int = 0):
    return bootstrap_ci(answered.astype(float), reps=reps, seed=seed)


def bootstrap_risk(answered: np.ndarray, correct: np.ndarray,
                   reps: int = 2000, seed: int = 0):
    idx = np.random.default_rng(seed).integers(0, len(answered), size=(reps, len(answered)))
    out = []
    for b in idx:
        m = answered[b] == 1
        out.append(float('nan') if m.sum() == 0 else 1 - correct[b][m].mean())
    out = np.asarray(out)
    return (float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975)))


def mcnemar(ans_a: np.ndarray, cor_a: np.ndarray,
            ans_b: np.ndarray, cor_b: np.ndarray) -> dict:
    """配对 McNemar：两次决策同时作答时，答对/答错的不一致格计数。"""
    both = (ans_a == 1) & (ans_b == 1)
    a_right = both & (cor_a == 1) & (cor_b == 0)
    b_right = both & (cor_a == 0) & (cor_b == 1)
    n01, n10 = int(a_right.sum()), int(b_right.sum())
    if n01 + n10 == 0:
        return dict(b=n01, c=n10, p=1.0)
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return dict(b=n01, c=n10, p=float(1 - chi2.cdf(stat, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default=os.path.join(CFG.RESULTS_DIR, 'oof_decisions.npz'))
    ap.add_argument('--alpha', type=float, default=None)
    ap.add_argument('--out', default=os.path.join(CFG.RESULTS_DIR, 'eval_main.csv'))
    a = ap.parse_args()

    z = np.load(a.oof)
    ans, cor = z['ans'], z['cor']
    alpha = float(z['alpha']) if a.alpha is None else a.alpha

    cov = float(ans.mean())
    risk = float('nan') if ans.sum() == 0 else float(1 - cor[ans == 1].mean())
    cov_ci = bootstrap_cov(ans)
    risk_ci = bootstrap_risk(ans, cor)

    row = dict(alpha=alpha, n=int(len(ans)), n_answer=int(ans.sum()),
               coverage=cov, cov_lo=cov_ci[0], cov_hi=cov_ci[1],
               risk=risk, risk_lo=risk_ci[0], risk_hi=risk_ci[1],
               acc_all=float(cor.mean()),
               acc_answered=float('nan') if ans.sum() == 0 else float(cor[ans == 1].mean()),
               acc_deferred=float('nan') if ans.sum() == len(ans) else float(cor[ans == 0].mean()),
               auc=auc(z['score'], cor))
    df = pd.DataFrame([row])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in row.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
