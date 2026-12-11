"""E6：γ 离散取值的并列处理（回应复核 K09 / W12）。

§4.4.2 中 1:2 加权覆盖率 0.379 高于两个单分量（各 0.350），低于等权 0.400。
论文的解释是「γ 只有六档离散取值，加权放大其份额后阈值附近的并列样本变多」。
本脚本对这解释做两个检验：
  1. 报告各方案在阈值处的并列样本数、作答条数；
  2. 给 γ 加极小随机扰动（打破并列）后重跑，看 1:2 的 0.379 是否稳定。
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_common as C

df = C.load()
F = C.add_scores(df)
y = F['correct'].values
folds_id = C.make_folds(len(df), 5, 0)
folds = [np.where(folds_id == f)[0] for f in range(5)]

SCHEMES = [('ours', 'equal mu+gamma'), ('mu2', 'mu:gamma=2:1'),
           ('agr2', 'mu:gamma=1:2'), ('mu_only', 'mu only'), ('agr_only', 'gamma only')]


def run(scheme, jitter=0.0, rng=None):
    covs, risks, tie_counts, na_counts = [], [], [], []
    for f in range(5):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(5) if j != f])

        Fcal = F.iloc[tr].copy()
        Fte = F.iloc[te].copy()
        if jitter > 0 and rng is not None:
            Fcal['agr'] = Fcal['agr'] + rng.normal(0, jitter, len(Fcal))
            Fte['agr'] = Fte['agr'] + rng.normal(0, jitter, len(Fte))

        cs, ts = C.build_scores(Fcal.reset_index(drop=True),
                                np.arange(len(Fcal)),
                                np.arange(len(Fte)), scheme) if False else (None, None)
        # 直接按 SCHEMES 手算，避免 index 语义依赖
        cols, w = C.SCHEMES[scheme]
        cs = np.zeros(len(Fcal)); ts = np.zeros(len(Fte))
        for c, wc in zip(cols, w):
            m, s = C.norm_stats(Fcal, c)
            cs += wc * (Fcal[c].values - m) / s
            ts += wc * (Fte[c].values - m) / s
        tot = float(sum(w)); cs /= tot; ts /= tot

        tau = C.choose_tau(cs, y[tr], 0.40)
        res = C.eval_rule(ts, y[te], tau)
        covs.append(res['cov']); risks.append(res['risk'])
        if tau is not None:
            tie_counts.append(int((np.abs(cs - tau) < 1e-12).sum()))
            na_counts.append(res['n_answer'])
    return dict(cov_mean=float(np.mean(covs)), cov_std=float(np.std(covs)),
                risk_mean=float(np.nanmean(risks)),
                ties_cal_mean=float(np.mean(tie_counts)) if tie_counts else 0.0,
                n_answer_mean=float(np.mean(na_counts)) if na_counts else 0.0)


out = {'env': C.env_info(), 'alpha': 0.40, 'jitter_levels': {}, 'schemes': {}}
rng = np.random.default_rng(12345)

print('=== no jitter (original) ===')
for s, name in SCHEMES:
    r = run(s, 0.0, rng)
    out['schemes'][s] = dict(name=name, **r)
    print(f'{name:18s} cov={r["cov_mean"]:.4f}+-{r["cov_std"]:.4f} risk={r["risk_mean"]:.3f} '
          f'ties={r["ties_cal_mean"]:.1f} n_ans={r["n_answer_mean"]:.0f}')

print('\n=== jitter to break gamma ties (std = sigma_gamma_cal / 10) ===')
for lvl_name, jit in [('sigma/10', 0.1), ('sigma/5', 0.2), ('sigma/2', 0.5)]:
    out['jitter_levels'][lvl_name] = {}
    for s, name in SCHEMES:
        reps = []
        for _ in range(20):
            r = run(s, jit, rng)
            reps.append(r['cov_mean'])
        m, sd = float(np.mean(reps)), float(np.std(reps))
        out['jitter_levels'][lvl_name][s] = dict(name=name, cov_mean=m, cov_std_over_reps=sd)
        print(f'  {lvl_name:8s} {name:18s} cov={m:.4f}+-{sd:.4f}')

C.save_json(out, os.path.join(C.SUPP, 'e6_tie_break.json'))
print('\nsaved e6_tie_break.json')
