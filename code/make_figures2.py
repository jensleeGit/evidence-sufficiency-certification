"""补充实验图：与 make_figures.py 共用色板与样式，单独成文件便于按需重绘。

fig16  正确/错误样本在子集族上的轨迹密度（ridge 式分层小提琴）
fig17  不同 α 下的作答/弃答構成与弃答样本的证据覆盖分布对比
fig18  统计量之间的秩相关矩阵（含 ours，用 diverging 色带而非默认 colormap）
"""

# ---------------------------------------------------------------- 语言层
import os as _os
LANG = _os.environ.get('FIGLANG', 'zh')


def T(zh, en):
    """返回当前语言下的文本。"""
    return en if LANG == 'en' else zh

import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import rankdata

from make_figures import C, RES, RAW, FIG, style, save, load_probe, P

C2 = dict(navy='#3D5A80', sand='#D9C6A5', olive='#8A9B6E', brick='#A25B4E',
          slate='#6C7A89', mist='#E6EAEE')


# ---------------------------------------------------------------- 图 16
def fig_traj_density():
    # ridge 式分层密度图：每个视图一行，答对/答错各自的分布沿纵向错开。
    from scipy.stats import gaussian_kde
    df = load_probe()
    recs = []
    for _, r in df.iterrows():
        pf = P(r, 'full')
        y = int(np.argmax(pf))
        loso = [P(r, f'loso{i}')[y] for i in range(5)]
        sg = [P(r, f'single{i}')[y] for i in range(5)]
        recs.append(dict(empty=P(r, 'empty')[y], top2=P(r, 'top2')[y],
                         top3=P(r, 'top3')[y], full=pf[y],
                         loso=np.mean(loso), single=np.mean(sg),
                         ok=int(y == r['answer_index'])))
    D = pd.DataFrame(recs)
    keys = ['empty', 'top2', 'top3', 'full', 'loso', 'single']
    labels = [T('空集', 'Empty set'), 'k=2', 'k=3', 'k=5', T('留一均值', 'Leave-one-out mean'), T('单图均值', 'Singleton mean')]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    step, half = 0.95, 0.33
    grid = np.linspace(0.0, 1.0, 220)
    for i, (k, lab) in enumerate(zip(keys, labels)):
        base = -i * step
        for ok, c, sgn in [(0, C['red'], -1), (1, C['blue'], 1)]:
            v = D[D.ok == ok][k].values
            dens = gaussian_kde(v, bw_method=0.28)(grid)
            dens = dens / dens.max() * half
            ax.fill_between(grid, base, base + sgn * dens, color=c, alpha=0.33,
                            linewidth=0)
            ax.plot(grid, base + sgn * dens, color=c, lw=1.2)
            med = float(np.median(v))
            ax.plot([med, med], [base, base + sgn * dens.max() * 0.92],
                    color=c, lw=1.0, ls=(0, (2, 2)))
            ax.annotate(f'{med:.2f}', (med, base + sgn * (half + 0.10)),
                        ha='center', fontsize=7.6, color=c)
    ax.axhline(0, color=C['gray'], lw=0.7, ls=':')
    for i in range(1, len(keys)):
        ax.axhline(-i * step + step / 2, color=C['light'], lw=0.8, zorder=0)
    ax.set_yticks([-i * step for i in range(len(keys))])
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel(T('该视图上 ŷ 的概率', 'Probability of ŷ on this view'))
    ax.set_title(T('答对与答错样本在各视图上的支持度分布', 'Support distribution across views for correct and wrong samples'), loc='left')
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=C['blue'], lw=2),
               Line2D([], [], color=C['red'], lw=2)],
              [T('答对（上）', 'Correct (top)'), T('答错（下）', 'Wrong (bottom)')], loc='upper right', fontsize=8.5)
    ax.grid(False)
    save(fig, 'fig10_view_density')


# ---------------------------------------------------------------- 图 17
def fig_selective_gain():
    df = load_probe()
    p = os.path.join(RES, 'decisions.npz')
    if not os.path.exists(p):
        print('skip fig17: decisions.npz 尚未生成')
        return
    z = np.load(p)
    idx = z['idx']                          # 分析时的行号，探针仍在追加，须按 idx 对齐
    pos = pd.Series(np.arange(len(df)), index=df['idx'].values)
    sel = pos.loc[idx].values
    ans, cor = z['ans'], z['cor']           # α=0.40 的折外作答与正确标记
    yh = np.array([int(np.argmax(P(r, 'full'))) for _, r in df.iterrows()])
    ok_all = (yh == df['answer_index'].values).astype(int)
    n = len(sel)
    ans = ans[:n]; ok_all = ok_all[sel]
    df = df.iloc[sel].reset_index(drop=True)
    grp = [(T('作答', 'Answered'), ans == 1), (T('弃答', 'Abstained'), ans == 0)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9),
                             gridspec_kw={'width_ratios': [1.15, 1, 1]})
    ax = axes[0]
    # 阈值前后的准确率分解：全部作答 vs 仅作答部分
    frac = [1.0, ans.mean()]
    acc = [ok_all.mean(), (ok_all[ans == 1].mean() if ans.sum() else np.nan)]
    ax.plot([0, 1], acc, color=C['blue'], marker='o', lw=1.8, ms=6)
    for x, y, t in zip([0, 1], acc, [f'{acc[0]:.3f}', f'{acc[1]:.3f}']):
        if y == y:
            ax.annotate(t, (x, y), textcoords='offset points',
                        xytext=(6 if x == 0 else -32, 6), fontsize=9.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([T('全部作答', 'Answer all'), T('仅高分作答', 'High-score answering only')])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylabel(T('答案准确率', 'Answer accuracy'))
    ax.set_title(T('(a) 弃答带来的准确率变化', '(a) Accuracy change from abstention'), loc='left')

    ax2 = axes[1]
    for (lab, m), c in zip(grp, [C['blue'], C['red']]):
        ax2.hist(ok_all[m], bins=np.linspace(-0.5, 1.5, 3), density=True,
                 alpha=0.55, color=c, label=f'{lab}（{m.sum()} 条）',
                 edgecolor='white', rwidth=0.7)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels([T('答错', 'Wrong'), T('答对', 'Correct')])
    ax2.set_ylabel(T('组内比例', 'Within-group share'))
    ax2.set_title(T('(b) 两组内部的正确构成', '(b) Correct composition within each group'), loc='left')
    ax2.legend(loc='upper left', fontsize=8.5)

    ax3 = axes[2]
    gt = df['n_gt'].values
    cov_est = np.minimum(1.0, gt / 5.0)
    for (lab, m), c in zip(grp, [C['blue'], C['red']]):
        v = cov_est[m]
        ax3.scatter(np.full_like(v, 0 if lab == T('作答', 'Answered') else 1)
                    + (np.random.default_rng(3).random(len(v)) - 0.5) * 0.18,
                    v, s=6, alpha=0.30, color=c, linewidths=0)
        ax3.plot([(-0.18 if lab == T('作答', 'Answered') else 0.82), (0.18 if lab == T('作答', 'Answered') else 1.18)],
                 [v.mean()] * 2, color=c, lw=2.4)
    ax3.set_xticks([0, 1]); ax3.set_xticklabels([T('作答', 'Answered'), T('弃答', 'Abstained')])
    ax3.set_ylabel(T('真实证据覆盖率（n_gt/5）', 'Ground-truth evidence coverage (n_gt/5)'))
    ax3.set_ylim(0, 1.1)
    ax3.set_title(T('(c) 两组的证据覆盖', '(c) Evidence coverage of the two groups'), loc='left')
    fig.tight_layout()
    save(fig, 'fig16_selective_gain')


# ---------------------------------------------------------------- 图 18
def fig_corr_matrix():
    s = json.load(open(os.path.join(RES, 'summary.json')))
    df = load_probe()
    cols = []
    for _, r in df.iterrows():
        pf = P(r, 'full'); y = int(np.argmax(pf))
        loso = [P(r, f'loso{i}') for i in range(5)]
        sg = [P(r, f'single{i}') for i in range(5)]
        cols.append(dict(
            mu=np.mean([x[y] - np.sort(x)[-2] for x in loso]),
            agr=np.mean([int(np.argmax(x) == y) for x in sg]),
            maxp=pf[y],
            neg_ent=float(np.sum(pf * np.log(pf + 1e-12))),
            kl=float(np.sum(pf * np.log((pf + 1e-12) /
                                        (P(r, 'empty') + 1e-12)))),
            ok=int(y == r['answer_index'])))
    D = pd.DataFrame(cols)
    # 加入合成分数
    z = lambda v: (v - v.mean()) / (v.std(ddof=1) + 1e-9)
    D['ours'] = (z(D['mu']) + z(D['agr'])) / 2
    names = ['ours', 'mu', 'agr', 'maxp', 'neg_ent', 'kl', 'ok']
    lab = {'ours': 'μ+α', 'mu': 'μ', 'agr': 'α', 'maxp': 'max p',
           'neg_ent': T('负熵', 'Negative entropy'), 'kl': 'KL', 'ok': T('正确', 'Correct')}
    R = D[names].corr(method='spearman').values
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'muted_div', ['#5D7FA3', '#EEF1F4', '#C08A72'])
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(R, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center', fontsize=8.6,
                    color='white' if abs(R[i, j]) > 0.78 else C['ink'])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([lab[x] for x in names], rotation=30, ha='right')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([lab[x] for x in names])
    ax.grid(False)
    ax.set_title(T('各统计量的 Spearman 秩相关', 'Spearman rank correlation of the statistics'), loc='left')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(T('相关系数', 'Correlation'), fontsize=9)
    save(fig, 'fig07_rank_corr')


if __name__ == '__main__':
    style()
    for fn in [fig_traj_density, fig_selective_gain, fig_corr_matrix]:
        try:
            fn()
        except Exception as e:
            print('FAIL', fn.__name__, type(e).__name__, e)
