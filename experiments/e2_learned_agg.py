"""E2：学习式聚合基线（对齐 supp_common.py 的接口）。

审稿疑点：2k+2 个视图是否只是「另一种集合级特征」，一个廉价的逻辑回归就够了。

三组对比（同一 5 折，与正文同协议）：
  equal             正文方案：等权 μ+γ（这里字段名是 mu / agr）
  full_lr           只用全集视图可免费得到的特征训练逻辑回归
  full_mu_agr_lr    全集特征 + μ + 一致率，一起训练逻辑回归

关键判据：alpha=0.40 时 full_lr 与 equal 的覆盖率差是否小于折间标准差。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_common as C


def extra_features(df, F):
    """全集视图可免费得到的补充特征（maxp / neg_ent / margin 已在 F 中）。"""
    out = []
    for _, r in df.iterrows():
        pf = C.P(r, 'full')
        pf = np.clip(pf, 1e-12, 1)
        srt = np.sort(pf)[::-1]
        top2_ent = float(-(srt[:2] * np.log(srt[:2])).sum())
        out.append([top2_ent, float(srt[0] - srt[2]) if len(srt) > 2 else 0.0,
                    float(srt[0] / (abs(np.log(pf[int(np.argmax(pf))])) + 1.0))])
    return np.asarray(out, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--alphas', default='0.30,0.35,0.40,0.45')
    args = ap.parse_args()

    df = C.load()
    F = C.add_scores(df)
    Xf = np.column_stack([F['maxp'].values, F['neg_ent'].values,
                          F['margin'].values, extra_features(df, F)])
    y = F['correct'].values
    mu, agr = F['mu'].values, F['agr'].values
    print(f'rows={len(df)} full-features={Xf.shape[1]}', flush=True)

    alphas = [float(a) for a in args.alphas.split(',')]
    fold_id = C.make_folds(len(df), args.folds, args.seed)
    folds = [np.where(fold_id == f)[0] for f in range(args.folds)]
    results = {}

    for mode in ['equal', 'full_lr', 'full_mu_agr_lr']:
        per = {}
        for a in alphas:
            covs, risks, nons = [], [], []
            for f in range(args.folds):
                te = np.asarray(folds[f])
                tr = np.concatenate([folds[j] for j in range(args.folds) if j != f])

                if mode == 'equal':
                    cs, ts = C.build_scores(F, tr, te, 'ours')
                else:
                    Z = Xf if mode == 'full_lr' else np.column_stack([Xf, mu, agr])
                    m, s = Z[tr].mean(0), Z[tr].std(0) + 1e-8
                    Ztr, Zte = (Z[tr] - m) / s, (Z[te] - m) / s
                    from sklearn.linear_model import LogisticRegression
                    lr = LogisticRegression(max_iter=3000, C=1.0, random_state=args.seed)
                    lr.fit(Ztr, y[tr])
                    cs, ts = lr.decision_function(Ztr), lr.decision_function(Zte)

                tau = C.choose_tau(cs, y[tr], a)
                res = C.eval_rule(ts, y[te], tau)
                covs.append(res['cov']); risks.append(res['risk'])
                nons.append(1.0 if tau is None else 0.0)
            per[f'{a:.2f}'] = dict(alpha=a, cov_mean=float(np.mean(covs)),
                                   cov_std=float(np.std(covs)), cov_folds=[float(x) for x in covs],
                                   risk_mean=float(np.mean(risks)), risk_std=float(np.std(risks)),
                                   none_rate=float(np.mean(nons)))
            print(f'{mode:16s} a={a:.2f} cov={np.mean(covs):.3f}±{np.std(covs):.3f} '
                  f'risk={np.mean(risks):.3f} none={np.mean(nons):.2f}', flush=True)
        results[mode] = per

    eq = results['equal']['0.40']; fl = results['full_lr']['0.40']
    fm = results['full_mu_agr_lr']['0.40']
    diff = fl['cov_mean'] - eq['cov_mean']
    sd = eq['cov_std']
    verdict = ('equal-weight is sufficient (difference within fold noise)' if abs(diff) < sd
               else ('learned full-set aggregation wins' if diff > 0 else 'equal-weight wins'))
    out = dict(env=C.env_info(), n=len(df), folds=args.folds, seed=args.seed,
               delta=C.DELTA, grid=C.GRID, n_min=C.N_MIN, results=results,
               key_comparison=dict(alpha=0.40, equal=eq, full_lr=fl, full_mu_agr_lr=fm,
                                   diff_full_lr_minus_equal=float(diff),
                                   fold_sd_equal=float(sd), verdict=verdict))
    C.save_json(out, os.path.join(C.SUPP, 'e2_learned_agg.json'))
    print('VERDICT:', verdict, f'diff={diff:+.4f} fold_sd={sd:.4f}')


if __name__ == '__main__':
    main()
