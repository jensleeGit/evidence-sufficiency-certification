"""把第 4 章正文用到的全部数值汇总成一份快照，便于逐项核对与回填。

输入：database/results/ 下的 summary.json / stats.json / main_alpha_sweep.csv /
      ablation_scheme.csv / depth_sensitivity.csv / decisions.npz / dataset_stats.json
输出：database/results/numbers_snapshot.md

任何数值在正文中出现时都以此文件为准；探针数据更新后重跑本脚本再回填。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG

R = CFG.RESULTS_DIR
L = []


def p(s=''):
    L.append(s)


def f(x, nd=4):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def main():
    sm = json.load(open(os.path.join(R, 'summary.json')))
    st = json.load(open(os.path.join(R, 'stats.json')))
    ds = json.load(open(os.path.join(R, 'dataset_stats.json')))

    p('# 数值快照')
    p()
    p(f'- 探针样本量 n = {sm["n"]}')
    p(f'- 全答案准确率 = {sm["acc"]:.4f}')
    p()

    p('## 1 判别力（AUC，全样本描述性）')
    p()
    p('| 统计量 | AUC |')
    p('|---|---|')
    for k, v in sm['auc'].items():
        p(f'| {k} | {f(v)} |')
    p()

    p('## 2 数据集覆盖结构（全量，与探针无关）')
    p()
    p(f'- 完整覆盖 {ds["full_cover_n"]} 条，{ds["full_cover_rate"]:.4f}')
    p(f'- 零覆盖 {ds["zero_cover_n"]} 条，{ds["zero_cover_rate"]:.4f}')
    p(f'- 平均覆盖率 {ds["mean_gt_recall_at_5"]:.4f}')
    p()

    p('## 3 风险—覆盖率（交叉拟合）')
    p()
    sw = pd.read_csv(os.path.join(R, 'main_alpha_sweep.csv'))
    meths = ['ours', 'maxp', 'neg_ent', 'margin']
    for a in [0.30, 0.35, 0.40, 0.45]:
        p(f'### α = {a:.2f}')
        p()
        p('| 方法 | 覆盖率 | 折间标准差 | 条件风险 | 违背折数 |')
        p('|---|---|---|---|---|')
        for m in meths:
            r = sw[(sw.alpha == a) & (sw.method == m)].iloc[0]
            p(f'| {m} | {f(r.cov_mean)} | {f(r.cov_std)} | {f(r.risk_mean)} | {r.viol_folds}/5 |')
        p()

    p('## 4 表 1 口径（α=0.40，bootstrap 95%）')
    p()
    p('| 方法 | 作答数 | 覆盖率 | 覆盖率区间 | 风险 | 风险区间 |')
    p('|---|---|---|---|---|---|')
    for m in ['ours', 'maxp', 'neg_ent', 'margin']:
        d = st['alpha'][f'0.40|{m}']
        p(f'| {m} | {d["answer"]} | {f(d["cov"],3)} | '
          f'[{f(d["cov_lo"],3)}, {f(d["cov_hi"],3)}] | {f(d["risk"],3)} | '
          f'[{f(d["risk_lo"],3)}, {f(d["risk_hi"],3)}] |')
    p()

    p('## 5 显著性')
    p()
    for a, d in st['mcnemar'].items():
        p(f'- α={a} McNemar vs {d["baseline"]}：本文独有正确 {d["ours_only"]}，'
          f'基线独有 {d["base_only"]}，p = {d["p"]:.3g}')
    for a, d in st['perm'].items():
        p(f'- α={a} 覆盖率置换 vs {d["baseline"]}：差值 {d["diff"]:.4f}，p = {d["p"]}')
    p()

    p('## 6 合成方式消融（α=0.40）')
    p()
    ab = pd.read_csv(os.path.join(R, 'ablation_scheme.csv'))
    p('| 合成 | 覆盖率 | 折间标准差 | 条件风险 |')
    p('|---|---|---|---|')
    for _, r in ab[ab.alpha == 0.40].iterrows():
        p(f'| {r.scheme} | {f(r.cov_mean)} | {f(r.cov_std)} | {f(r.risk_mean)} |')
    p()

    p('## 7 检索深度')
    p()
    dp = pd.read_csv(os.path.join(R, 'depth_sensitivity.csv'))
    p('| k | 方法 | α | 覆盖率 | 准确率 |')
    p('|---|---|---|---|---|')
    for _, r in dp.iterrows():
        p(f'| {r.k} | {r.method} | {r.alpha:.2f} | {f(r.cov_mean)} | {f(r.acc_mean)} |')
    p()

    p('## 8 弃答前后的分组（α=0.40，折外）')
    p()
    z = np.load(os.path.join(R, 'decisions.npz'))
    ans = z['ans']
    ok = z['corall'] if 'corall' in z.files else z['cor']
    na = int(ans.sum())
    p(f'- 作答 {na} 条，其中正确 {int(ok[ans == 1].sum())}，'
      f'准确率 {ok[ans == 1].mean():.4f}')
    p(f'- 弃答 {len(ans) - na} 条，其中正确 {int(ok[ans == 0].sum())}，'
      f'准确率 {ok[ans == 0].mean():.4f}')
    p(f'- 全作答准确率 {ok.mean():.4f}，一致口径（decisions.npz 的 n = {len(ans)}）')

    out = os.path.join(R, 'numbers_snapshot.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('写出', out)


if __name__ == '__main__':
    main()
