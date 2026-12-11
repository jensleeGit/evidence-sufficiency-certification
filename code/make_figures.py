"""实验数据图：从 database/results 与探针记录生成全部 matplotlib 图。

配色采用低饱和期刊色板，所有图 300 DPI，坐标轴刻度向内，图例置于数据区外。
不使用普通柱状图展示模型性能。
"""
import os

# ---------------------------------------------------------------- 语言层
import os as _os
LANG = _os.environ.get('FIGLANG', 'zh')


def T(zh, en):
    """返回当前语言下的文本。"""
    return en if LANG == 'en' else zh

import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, FancyArrowPatch
import matplotlib.patheffects as pe

RES = os.environ.get('MRAG_RES', 'database/results')
RAW = os.environ.get('MRAG_RAW', 'database/raw')
FIG = os.environ.get('MRAG_FIG', 'figures')

C = dict(blue='#4A6FA5', teal='#4F9E93', orange='#CE8B54', purple='#8A7BB5',
         green='#6E9A56', red='#B5554F', gray='#8A9199', ink='#333B47',
         light='#DCE2E8')
METHOD_STYLE = {
    'ours':     dict(c=C['blue'],   m='o', lw=2.2, ls='-',  label=T('本文（μ+α）', 'Ours (μ+γ)')),
    'maxp':     dict(c=C['orange'], m='s', lw=1.5, ls='--', label=T('最大概率', 'Max probability')),
    'neg_ent':  dict(c=C['teal'],   m='^', lw=1.5, ls='-.', label=T('负熵', 'Negative entropy')),
    'margin':   dict(c=C['purple'], m='v', lw=1.5, ls=':',  label=T('概率间隔', 'Probability margin')),
    'kl':       dict(c=C['red'],    m='D', lw=1.5, ls='-',  label=T('KL 幅度', 'KL magnitude')),
    'contrast': dict(c=C['gray'],   m='x', lw=1.5, ls='--', label=T('无关图对照差', 'Irrelevant-image contrast')),
}


def style():
    plt.rcParams.update({
        'font.family': (['DejaVu Sans'] if LANG == 'en' else ['Noto Sans CJK SC', 'Noto Serif CJK SC', 'DejaVu Sans']),
        'axes.unicode_minus': False,
        'font.size': 10.5,
        'axes.labelsize': 11.5,
        'axes.titlesize': 12.5,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 9.5,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,
        'grid.color': '#B8C0C8',
        'axes.edgecolor': '#5A6572',
        'axes.linewidth': 0.9,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'legend.frameon': False,
    })


def save(fig, name):
    p = os.path.join(FIG, name + '.png')
    fig.savefig(p, facecolor='white')
    plt.close(fig)
    print('saved', p)


def load_probe():
    rows = [json.loads(l) for l in open(os.path.join(RAW, 'probe_scores.jsonl'))]
    return pd.DataFrame(rows)


def P(row, key):
    return np.asarray(row['probs'][key], dtype=float)


# ------------------------------------------------------- 图 5 数据覆盖结构
def fig_coverage():
    st = json.load(open(os.path.join(RES, 'dataset_stats.json')))
    sc = st['coverage_by_scenario']
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.46)

    ax = fig.add_subplot(gs[0])
    keys = sorted(sc, key=lambda k: sc[k])
    vals = [sc[k] for k in keys]
    cnt = [st['scenario'][k] for k in keys]
    y = np.arange(len(keys))
    ax.hlines(y, 0, vals, color=C['light'], lw=2.4, zorder=1)
    ax.scatter(vals, y, s=[16 + c * 0.5 for c in cnt], c=C['blue'],
               edgecolor='white', linewidth=0.8, zorder=3)
    ax.axvline(st['mean_gt_recall_at_5'], color=C['red'], ls='--', lw=1.1, zorder=2)
    ax.text(st['mean_gt_recall_at_5'] + 0.008, 8.35,
            f"全体均值 {st['mean_gt_recall_at_5']:.3f}",
            color=C['red'], fontsize=8.6, va='center')
    ax.set_yticks(y)
    ax.set_yticklabels([f'{k}（{st["scenario"][k]}）' for k in keys], fontsize=9)
    ax.set_xlabel(T('前 5 张检索图的证据覆盖率', 'Evidence coverage of the top-5 retrieved images'))
    ax.set_xlim(0, 0.46)
    ax.set_ylim(-0.7, 8.9)
    ax.set_title(T('(a) 分场景的证据覆盖率', '(a) Evidence coverage by scenario'), loc='left')

    ax2 = fig.add_subplot(gs[1])
    parts = [st['zero_cover_n'], st['N'] - st['zero_cover_n'] - st['full_cover_n'],
             st['full_cover_n']]
    labels = [f"零覆盖 {parts[0]}", f"部分覆盖 {parts[1]}", f"完整覆盖 {parts[2]}"]
    cols = [C['red'], C['light'], C['green']]
    wedges, _ = ax2.pie(parts, colors=cols, startangle=90, counterclock=False,
                        wedgeprops=dict(width=0.40, edgecolor='white', linewidth=1.4))
    ax2.text(0, 0.08, f"{st['N']}", ha='center', va='center', fontsize=14,
             color=C['ink'])
    ax2.text(0, -0.18, T('条查询', ' queries'), ha='center', va='center', fontsize=8.6,
             color=C['gray'])
    ax2.legend(wedges, [f"{l}（{p / st['N'] * 100:.1f}%）" for l, p in zip(labels, parts)],
               loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3,
               handlelength=0.9, fontsize=8.2, columnspacing=0.9)
    ax2.set_title(T('(b) 覆盖完整度分布', '(b) Coverage completeness distribution'), loc='left')
    save(fig, 'fig05_coverage_structure')


# ------------------------------------------------------- 图 6 判别力对比
def fig_auc():
    s = json.load(open(os.path.join(RES, 'summary.json')))
    auc = s['auc']
    order = [('ours', T('本文 μ+α', 'Ours μ+γ')), ('agr_only', T('α 单独', 'γ alone')), ('neg_ent', T('负熵', 'Negative entropy')),
             ('maxp', T('最大概率', 'Max probability')), ('mu_only', T('μ 单独', 'μ alone')), ('margin', T('概率间隔', 'Probability margin')),
             ('rev', T('逆序一致', 'Reverse-order agreement')), ('neg_flip', T('留一翻转率', 'Leave-one-out flip rate')), ('rho_only', T('保留率 ρ', 'Retention ρ')),
             ('kl', T('KL 幅度', 'KL magnitude')), ('contrast', T('无关图对照', 'Irrelevant-image control'))]
    order = [o for o in order if o[0] in auc]
    names = [n for _, n in order]
    vals = [auc[k] for k, _ in order]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    y = np.arange(len(names))[::-1]
    for yy, (k, _), v in zip(y, order, vals):
        c = C['blue'] if k == 'ours' else (C['red'] if v < 0.5 else C['gray'])
        ax.plot([0.45, v], [yy, yy], color=c, lw=1.6, alpha=0.55, zorder=1)
        ax.scatter([v], [yy], s=78 if k == 'ours' else 52, color=c,
                   edgecolor='white', linewidth=1.1, zorder=3)
        ax.text(v + 0.012, yy, f'{v:.3f}', va='center', fontsize=9.2,
                color=C['red'] if v < 0.5 else C['ink'],
                fontweight='700' if k == 'ours' else 'normal')
    ax.axvline(0.5, color=C['ink'], lw=1.0, ls='--', zorder=0)
    ax.text(0.506, -0.58, T('随机水平 0.5', 'Chance level 0.5'), fontsize=8.6, color=C['ink'], va='center')
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0.42, 0.88)
    ax.set_ylim(-0.7, len(names) - 0.05)
    ax.set_xlabel(T('AUC（区分答案对错的能力）', 'AUC (discriminating correct from wrong)'))
    ax.grid(axis='y', visible=False)
    save(fig, 'fig06_auc_ranking')


# ------------------------------------------------------- 图 7 风险-覆盖率曲线
def fig_risk_coverage():
    df = pd.read_csv(os.path.join(RES, 'main_alpha_sweep.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for meth, stl in METHOD_STYLE.items():
        d = df[df.method == meth].sort_values('alpha')
        if d.empty:
            continue
        m = d['cov_mean'].values > 0
        axes[0].plot(d['alpha'][m], d['cov_mean'][m], color=stl['c'], marker=stl['m'],
                     lw=stl['lw'], ls=stl['ls'], ms=4.2, label=stl['label'])
        r = d['risk_mean'].values
        ok = m & ~np.isnan(r)
        axes[1].plot(d['alpha'][ok], r[ok], color=stl['c'], marker=stl['m'],
                     lw=stl['lw'], ls=stl['ls'], ms=4.2)
    # 竖线标出所有方法同时可认证的最低风险水平
    axes[1].axvline(0.35, color=C['gray'], lw=0.9, ls=':', zorder=0)
    axes[1].text(0.352, 0.215, 'α = 0.35', fontsize=8.4, color=C['gray'])
    axes[0].set_xlabel(T('目标风险水平 α', 'Target risk level α'))
    axes[0].set_ylabel(T('覆盖率（作答比例）', 'Coverage (answer rate)'))
    axes[0].set_title(T('(a) 给定 α 下可达到的覆盖率', '(a) Certified coverage at a given α'), loc='left')
    ax = axes[1]
    ax.plot([0.2, 0.47], [0.2, 0.47], color=C['ink'], ls='--', lw=1.0)
    ax.text(0.395, 0.405, T('风险 = α', 'Risk = α'), fontsize=9, color=C['ink'], rotation=36)
    ax.set_xlim(0.19, 0.47)
    ax.set_ylim(0.2, 0.47)
    ax.set_xlabel(T('目标风险水平 α', 'Target risk level α'))
    ax.set_ylabel(T('测试集实测条件风险', 'Measured conditional risk on test folds'))
    ax.set_title(T('(b) 实测风险是否守住 α', '(b) Whether measured risk stays under α'), loc='left')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    save(fig, 'fig08_risk_coverage')


# ------------------------------------------------------- 图 8 消融
def fig_ablation():
    df = pd.read_csv(os.path.join(RES, 'ablation_scheme.csv'))
    d = df[df.alpha == 0.40].set_index('scheme')
    order = ['ours', 'mu2', 'agr2', 'mu_only', 'agr_only', 'rho_only', 'mu_rho']
    label = {'ours': T('μ+α 等权', 'μ+γ equal weight'), 'mu2': 'μ:α = 2:1', 'agr2': 'μ:α = 1:2',
             'mu_only': T('仅 μ', 'μ only'), 'agr_only': T('仅 α', 'γ only'), 'rho_only': T('仅 ρ', 'ρ only'),
             'mu_rho': 'μ+ρ'}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(order))[::-1]
    for yy, k in zip(y, order):
        cov = float(d.loc[k, 'cov_mean'])
        std = float(d.loc[k, 'cov_std'])
        c = C['blue'] if k == 'ours' else C['gray']
        ax.hlines(yy, 0, cov, color=C['light'], lw=2.2, zorder=1)
        ax.errorbar(cov, yy, xerr=std, fmt='none', ecolor=c, elinewidth=1.0,
                    capsize=2.5, alpha=0.75, zorder=2)
        ax.scatter([cov], [yy], s=80 if k == 'ours' else 48, color=c,
                   edgecolor='white', linewidth=1.0, zorder=3)
        ax.text(cov + std + 0.012, yy, f'{cov:.3f}', va='center', fontsize=9,
                color=C['ink'], fontweight='600' if k == 'ours' else 'normal')
    ax.set_yticks(y)
    ax.set_yticklabels([label[k] for k in order])
    ax.set_xlabel(T('可认证覆盖率（α = 0.40，误差棒为 5 折标准差）', 'Certified coverage (α = 0.40; error bars: 5-fold SD)'))
    ax.set_xlim(0, 0.42)
    ax.grid(axis='y', visible=False)
    ax.set_title(T('七种打分合成方式的覆盖率对比', 'Coverage of seven score-combination schemes'), loc='left')
    save(fig, 'fig09_ablation_scheme')


# ------------------------------------------------------- 图 9 检索深度
def fig_depth():
    df = pd.read_csv(os.path.join(RES, 'depth_sensitivity.csv'))
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    cols = {0.35: C['teal'], 0.40: C['blue'], 0.45: C['purple']}
    for meth, mkr, ls in [('ours', 'o', '-'), ('maxp', 's', '--')]:
        for a in [0.35, 0.40, 0.45]:
            d = df[(df.method == meth) & (df.alpha == a)].sort_values('k')
            ax.plot(d['k'], d['cov_mean'],
                    color=cols[a], marker=mkr, ls=ls, lw=1.8 if meth == 'ours' else 1.2,
                    ms=6 if meth == 'ours' else 4.5, mfc=cols[a] if meth == 'ours' else 'white',
                    label=f'本文 α={a:.2f}' if meth == 'ours' else None)
    ax2 = ax.twinx()
    d = df[(df.method == 'ours') & (df.alpha == 0.40)].sort_values('k')
    ax2.plot(d['k'], d['acc_mean'], color=C['gray'], lw=1.0, ls=':',
             marker='D', ms=3.5, label=T('点预测准确率', 'Point-prediction accuracy'))
    ax2.set_ylabel(T('点预测准确率', 'Point-prediction accuracy'), color=C['gray'])
    ax2.tick_params(axis='y', colors=C['gray'])
    ax2.grid(False)
    ax.set_xticks([2, 3, 5])
    ax.set_xlabel(T('检索深度 k', 'Retrieval depth k'))
    ax.set_ylabel(T('可认证覆盖率', 'Certified coverage'))
    ax.set_ylim(-0.02, 0.47)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)
    ax.annotate(T('k≤3 时无可行阈值', 'no feasible threshold for k≤3'), xy=(2.6, 0.02), fontsize=8.5, color=C['gray'])
    save(fig, 'fig13_depth_sensitivity')


# ------------------------------------------------------- 图 10 分数分布
def fig_score_dist():
    df = load_probe()
    recs = []
    for _, r in df.iterrows():
        pf = P(r, 'full')
        y = int(np.argmax(pf))
        loso = [P(r, f'loso{i}') for i in range(5)]
        sg = [P(r, f'single{i}') for i in range(5)]
        mu = np.mean([x[y] - np.sort(x)[-2] for x in loso])
        agr = np.mean([int(np.argmax(x) == y) for x in sg])
        recs.append(dict(mu=mu, agr=agr, ok=int(y == r['answer_index'])))
    D = pd.DataFrame(recs)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, col, name in [(axes[0], 'mu', T('(a) 留一判别间隔 μ', '(a) Leave-one-out margin μ')),
                          (axes[1], 'agr', T('(b) 单图一致率 α', '(b) Singleton agreement rate γ'))]:
        for ok, c, lab in [(1, C['blue'], T('答对', 'Correct')), (0, C['red'], T('答错', 'Wrong'))]:
            v = D[D.ok == ok][col]
            ax.hist(v, bins=np.linspace(D[col].min(), D[col].max(), 22),
                    density=True, alpha=0.45, color=c, label=lab, edgecolor='white',
                    linewidth=0.5)
        ax.set_xlabel(name.split(' ')[1])
        ax.set_ylabel(T('概率密度', 'Probability density'))
        ax.set_title(name, loc='left')
        ax.legend(loc='upper left' if col == 'mu' else 'upper right')
    fig.tight_layout()
    save(fig, 'fig11_score_distribution')


# ------------------------------------------------------- 图 11 子集干预轨迹
def fig_trajectory():
    df = load_probe()
    # 选三条代表样本：答对且高一致、答错且单图独撑、答错且集体遗漏
    recs = []
    for _, r in df.iterrows():
        pf = P(r, 'full'); y = int(np.argmax(pf))
        sg = [int(np.argmax(P(r, f'single{i}')) == y) for i in range(5)]
        loso = [P(r, f'loso{i}')[y] for i in range(5)]
        recs.append((r, y, sum(sg), float(np.mean(loso)), int(y == r['answer_index'])))
    # 三类各取最典型的一条：多图一致支撑要求空集先验低（能看出证据的抬升），
    # 单图独撑要求全集概率仍高（高置信是真陷阱），集体遗漏要求全集几乎没被抬起。
    # (a) 多图一致支撑：答对、五张单图全票、全集概率高且每个留一视图都不回落；
    #     在满足条件的样本里取空集先验最高的一条，证据的抬升最容易读出。
    good = [x for x in recs if x[4] == 1 and x[2] == 5
            and P(x[0], 'empty')[x[1]] <= 0.25
            and P(x[0], 'full')[x[1]] >= 0.85
            and min(P(x[0], f'loso{j}')[x[1]] for j in range(5)) >= 0.5]
    good.sort(key=lambda x: -P(x[0], 'empty')[x[1]])
    # (b) 单图独撑：答错、仅一张单图支持、全集概率仍高，且留一视图上至少两个
    #     判别间隔小于 0.3（概率没塌但优势在塌）；条件内取 μ 最小者最典型。
    def _mu(x):
        return float(np.mean([
            P(x[0], f'loso{j}')[x[1]]
            - max(P(x[0], f'loso{j}')[q] for q in range(4) if q != x[1])
            for j in range(5)]))

    single = [x for x in recs if x[4] == 0 and x[2] == 1
              and P(x[0], 'full')[x[1]] >= 0.8
              and sum(P(x[0], f'loso{j}')[x[1]]
                      - max(P(x[0], f'loso{j}')[q] for q in range(4) if q != x[1])
                      < 0.3 for j in range(5)) >= 2]
    single.sort(key=_mu)
    # (c) 集体遗漏：答错、五张单图无一支持、全集概率接近四选一先验。
    collect = [x for x in recs if x[4] == 0 and x[2] == 0
               and P(x[0], 'full')[x[1]] <= 0.45]
    picks = [good[0] if good else recs[0], single[0] if single else recs[1],
             collect[0] if collect else recs[2]]
    names = [T('多图一致支撑', 'Multi-image support'), T('单图独撑', 'Single-image support'), T('集体遗漏', 'Collective omission')]
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = GridSpec(1, 3, wspace=0.34)
    for i, ((r, y, _, _, ok), nm) in enumerate(zip(picks, names)):
        ax = fig.add_subplot(gs[i])
        keys = ['empty', 'top2', 'top3', 'full'] + [f'single{j}' for j in range(5)]
        labels = ['∅', 'k=2', 'k=3', 'k=5'] + [f'{{{j+1}}}' for j in range(5)]
        vals = [P(r, k)[y] for k in keys]
        xs = np.arange(len(keys))
        ax.plot(xs[:4], vals[:4], color=C['blue'], marker='o', ms=4.5, lw=1.6,
                label=T('集合视图', 'Set views'))
        ax.plot(xs[3:], vals[3:], color=C['orange'], marker='s', ms=4.5, lw=1.6,
                label=T('单图视图', 'Singleton views'))
        ax.axhline(0.25, color=C['gray'], ls=':', lw=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.0, rotation=0)
        ax.set_ylim(0, 1.02)
        ax.set_title(f'({chr(97+i)}) {nm}', loc='left', fontsize=11)
        ax.set_ylabel(T('ŷ 的概率', 'Probability of ŷ') if i == 0 else '')
        if i == 0:
            ax.legend(loc='lower left', fontsize=8.5)
    save(fig, 'fig12_intervention_trajectory')


# ------------------------------------------------------- 图 12 混淆方向
def fig_error_flow():
    df = load_probe()
    from collections import Counter
    cnt = Counter()
    for _, r in df.iterrows():
        y = int(np.argmax(P(r, 'full')))
        t = int(r['answer_index'])
        cnt[(t, y)] += 1
    M = np.zeros((4, 4))
    for (t, y), v in cnt.items():
        M[t, y] = v
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(M, cmap='BuPu', vmin=0, vmax=M.max() * 0.55)
    for i in range(4):
        for j in range(4):
            if M[i, j] > 0:
                ax.text(j, i, int(M[i, j]), ha='center', va='center', fontsize=9,
                        color='white' if M[i, j] > M.max() * 0.30 else C['ink'])
    ax.set_xticks(range(4)); ax.set_xticklabels(list('ABCD'))
    ax.set_yticks(range(4)); ax.set_yticklabels(list('ABCD'))
    ax.set_xlabel(T('模型作答', 'Model answer')); ax.set_ylabel(T('正确答案', 'Correct answer'))
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label(T('查询数', 'Number of queries'), fontsize=9)
    save(fig, 'fig15_confusion')


# ------------------------------------------------------- 图 13 校准样本量效应
def fig_calsize():
    """校准集规模对覆盖率与风险违反率的影响，读 calsize_sim.json。

    模拟设置：在全量 1353 条上随机划分校准集与测试集，n 为校准条数，
    α ∈ {0.40, 0.45}，每个 n 重复 200 次；阈值按式 (18) 的网格与
    Clopper-Pearson 约束选取。违反率定义为测试集实测风险超过 α 的次数比例。
    """
    p = os.path.join(RES, 'calsize_sim.json')
    if not os.path.exists(p):
        print('skip fig13: calsize_sim.json 尚未生成')
        return
    d = json.load(open(p))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    styles = {'0.4': (C['blue'], '-', 'o'), '0.45': (C['teal'], '--', '^')}
    for a, st in styles.items():
        c, ls, m = st
        n = np.array(d[a]['sizes']); cov = np.array(d[a]['cov']); sd = np.array(d[a]['std'])
        ax.plot(n, cov, color=c, ls=ls, marker=m, lw=1.9, ms=5,
                label=f'α = {float(a):.2f}')
        ax.fill_between(n, np.maximum(0, cov - sd), cov + sd, color=c, alpha=0.16,
                        linewidth=0)
    ax.set_xscale('log')
    ax.set_xticks(d['0.4']['sizes'])
    ax.set_xticklabels([str(x) for x in d['0.4']['sizes']])
    ax.set_xlabel(T('校准集规模 n', 'Calibration size n'))
    ax.set_ylabel(T('可认证覆盖率（带 ±1 标准差）', 'Certified coverage (±1 SD)'))
    ax.set_ylim(0, 0.70)
    ax2 = ax.twinx()
    n = np.array(d['0.45']['sizes'])
    ax2.plot(n, d['0.45']['viol'], color=C['red'], ls=':', marker='s', lw=1.3, ms=4,
             label=T('违反率（α = 0.45）', 'Violation rate (α = 0.45)'))
    ax2.set_ylabel(T('风险违反率', 'Risk violation rate'), color=C['red'])
    ax2.tick_params(axis='y', colors=C['red'])
    ax2.set_ylim(0, 0.30)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.8)
    save(fig, 'fig17_calibration_size')


# ------------------------------------------------------- 图 14 检索侧基线
def fig_retrieval():
    p = os.path.join(RES, 'clip_flickr30k.json')
    if not os.path.exists(p):
        print('skip retrieval fig')
        return
    d = json.load(open(p))
    models = [k for k in d if 'i2t' in d[k]]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    metrics = ['R@1', 'R@5', 'R@10']
    w = 0.34
    for i, mm in enumerate(models):
        for ax, key in [(axes[0], 'i2t'), (axes[1], 't2i')]:
            vals = [d[mm][key][m] for m in metrics]
            xs = np.arange(3) + (i - 0.5) * w
            ax.plot(xs, vals, marker='o' if i == 0 else 's', ms=6, lw=1.8,
                    color=[C['blue'], C['teal']][i], label=mm)
            for x, v in zip(xs, vals):
                ax.annotate(f'{v:.3f}', (x, v), textcoords='offset points',
                            xytext=(0, 7), ha='center', fontsize=8)
    for ax, t in [(axes[0], T('(a) 图到文检索', '(a) Image-to-text retrieval')), (axes[1], T('(b) 文到图检索', '(b) Text-to-image retrieval'))]:
        ax.set_xticks(range(3)); ax.set_xticklabels(metrics)
        ax.set_ylim(0.62, 1.04)
        ax.set_xlabel(T('评价指标', 'Metric')); ax.set_ylabel('Recall')
        ax.set_title(t, loc='left')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'fig18_retrieval_baseline')


# ------------------------------------------------------- 图 15 代价-收益
def fig_cost():
    # 2k+2 次前向的代价随 k 变化，与单次全集推理对比。
    ks = np.arange(2, 21)
    subs = 2 * ks + 2
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    ax.plot(ks, subs, color=C['blue'], lw=2.0, label=T('本文 2k+2 次前向', 'Ours, 2k+2 forwards'))
    ax.plot(ks, ks + 2, color=C['teal'], lw=1.5, ls='--', label=T('裁剪版 k+2 次', 'Trimmed k+2'))
    ax.plot(ks, 2 ** ks, color=C['red'], lw=1.4, ls=':', label=T('全子集 2^k 次', 'full subsets 2^k'))
    ax.set_yscale('log')
    ax.set_xlabel(T('检索深度 k', 'Retrieval depth k'))
    ax.set_ylabel(T('单条查询的前向次数', 'Forward passes per query'))
    ax.legend(loc='upper left')
    ax.annotate(T('k=20 时相差 5 个数量级', 'five orders of magnitude apart at k=20'), xy=(20, 2 ** 20), xytext=(11, 1e4),
                fontsize=9, color=C['ink'],
                arrowprops=dict(arrowstyle='->', color=C['gray'], lw=0.9))
    save(fig, 'fig14_cost')


def main():
    style()
    for fn in [fig_coverage, fig_auc, fig_risk_coverage, fig_ablation, fig_depth,
               fig_score_dist, fig_trajectory, fig_error_flow, fig_calsize,
               fig_retrieval, fig_cost]:
        try:
            fn()
        except Exception as e:
            print('FAIL', fn.__name__, type(e).__name__, e)


if __name__ == '__main__':
    main()
