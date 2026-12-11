"""E5：按证据覆盖分层的准确率与置信度（回应复核 K05 / W10）。

问题：论文的动机说「系统对覆盖程度毫无感知」，但从未按覆盖分档报告准确率或置信度。
本脚本用已有的 probe_scores.jsonl 直接算，不需要新前向。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_common as C

df = C.load()
F = C.add_scores(df)

rows = []
for i in range(len(df)):
    r = df.iloc[i]
    pf = C.P(r, 'full')
    p0 = C.P(r, 'empty')
    yhat = int(np.argmax(pf))
    n_gt = int(r['n_gt'])
    rows.append(dict(n_gt=n_gt, maxp=float(pf[yhat]),
                     neg_ent=float((pf * np.log(pf + 1e-12)).sum()),
                     margin=float(pf[yhat] - np.sort(pf)[-2]),
                     kl=float(np.sum(pf * np.log((pf + 1e-12) / (p0 + 1e-12)))),
                     correct=int(F.iloc[i]['correct'])))
D = pd.DataFrame(rows)

print('n_gt distribution:')
print(D.n_gt.value_counts().sort_index().to_string())

out = {'groups': [], 'overall': {}}

# 按 n_gt 分档（n_gt 是标注证据图数量，越少越难覆盖）
for g, sub in D.groupby('n_gt'):
    if len(sub) < 20:
        continue
    rec = dict(n_gt=int(g), n=int(len(sub)), acc=float(sub.correct.mean()),
               maxp=float(sub.maxp.mean()), neg_ent=float(sub.neg_ent.mean()),
               margin=float(sub.margin.mean()), kl=float(sub.kl.mean()))
    out['groups'].append(rec)
    print(f"n_gt={g} n={len(sub):4d} acc={rec['acc']:.3f} maxp={rec['maxp']:.3f} "
          f"margin={rec['margin']:.3f} kl={rec['kl']:.3f}")

out['overall'] = dict(
    n=len(D),
    acc_nan=float(D.correct.mean()),
    maxp_mean=float(D.maxp.mean()),
    corr_ngt_maxp_pearson=float(D.n_gt.corr(D.maxp)),
    corr_ngt_maxp_spearman=float(D.n_gt.corr(D.maxp, method='spearman')),
    corr_ngt_acc_pointbiserial=float(D.n_gt.corr(D.correct)),
    maxp_gap_full_vs_low=float(
        D[D.n_gt >= 4].maxp.mean() - D[D.n_gt <= 2].maxp.mean()) if (D.n_gt <= 2).any() else None,
)
print('overall:', json.dumps(out['overall'], ensure_ascii=False, indent=1))

# 三分档：低覆盖(1-2) / 中(3-4) / 高(5)
bins = [('low(1-2)', D.n_gt <= 2), ('mid(3-4)', (D.n_gt >= 3) & (D.n_gt <= 4)), ('high(5)', D.n_gt == 5)]
out['bins'] = []
for name, m in bins:
    sub = D[m]
    if len(sub) == 0:
        continue
    rec = dict(bin=name, n=int(len(sub)), acc=float(sub.correct.mean()),
               maxp=float(sub.maxp.mean()), margin=float(sub.margin.mean()),
               kl=float(sub.kl.mean()), neg_ent=float(sub.neg_ent.mean()))
    out['bins'].append(rec)
    print(f"{name:10s} n={len(sub):4d} acc={rec['acc']:.3f} maxp={rec['maxp']:.3f} "
          f"margin={rec['margin']:.3f} kl={rec['kl']:.3f}")

C.save_json(dict(env=C.env_info(), **out),
            os.path.join(C.SUPP, 'e5_coverage_strata.json'))
print('saved e5_coverage_strata.json')
