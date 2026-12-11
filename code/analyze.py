"""共形风险控制实验：集合级充分性打分的校准与评测。

输入：database/raw/probe_scores.jsonl
      每条查询记录 16 个子集下模型对四个选项的答案分布。
输出：database/results/*.csv、*.json

评测协议
  - 5 折交叉拟合：每折轮流作校准集，其余作测试集；打分函数的标准化统计量
    只用校准折估计，避免信息泄漏。
  - 校准集上按选择性条件风险做阈值选择：对候选阈值 tau，作答集
    A(tau) = {s >= tau}，条件风险 R = P(答错 | 作答)，用 Clopper-Pearson
    上界检验 R <= alpha，网格上按并界把失败概率压到 delta/grid。
  - 测试集上报告：覆盖率、作答子集的实际错误率、以及风险是否超 alpha。
  - 所有方法共用同一份干预数据，差别只在打分函数，因此差异全部来自分数本身。
"""
import os
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import beta, mannwhitneyu

OUT = os.environ.get('MRAG_RES', 'database/results')
EPS = 1e-12
KS = [2, 3, 5]


# ---------------------------------------------------------------- 读数据
def load(path):
    rows = [json.loads(l) for l in open(path)]
    return pd.DataFrame(rows)


def P(row, key):
    return np.asarray(row['probs'][key], dtype=float)


# ---------------------------------------------------------------- 候选统计量
def feats(row, k=5):
    """从子集族的答案分布里抽出候选统计量。

    full     ：5 张检索图全部送入
    empty    ：只给问题，不给图
    top{k}   ：只给检索排序前 k 张
    loso{i}  ：去掉第 i 张
    single{i}：只给第 i 张
    rand5    ：换成相邻样本的 5 张无关图（对照）
    """
    key = 'full' if k == 5 else f'top{k}'
    pf = P(row, key)
    p0 = P(row, 'empty')
    yhat = int(np.argmax(pf))
    runup = float(np.sort(pf)[-2])

    # 幅度型：与空集的 KL，即 Utility-Oriented 一文的信息增益口径
    kl = float(np.sum(pf * np.log((pf + EPS) / (p0 + EPS))))
    # 方向性：与无关图同位置概率之差
    contrast = float(pf[yhat] - P(row, 'rand5')[yhat])
    # 基础基线
    maxp = float(pf[yhat])
    neg_ent = float(np.sum(pf * np.log(pf + EPS)))
    margin = float(pf[yhat] - runup)

    # 稳定性与一致性只在 k=5 的留一/单图干预下定义
    mu = mu_min = rho = agr = flip = rev = np.nan
    rev = float(int(np.argmax(P(row, 'full_rev')) == yhat))
    if k == 5:
        loso = [P(row, f'loso{i}') for i in range(5)]
        single = [P(row, f'single{i}') for i in range(5)]
        margins = np.array([x[yhat] - np.sort(x)[-2] for x in loso])
        mu = float(margins.mean())
        mu_min = float(margins.min())
        rho = float(np.mean([x[yhat] / (pf[yhat] + 1e-8) for x in loso]))
        agr = float(np.mean([int(np.argmax(x) == yhat) for x in single]))
        flip = float(np.mean([int(np.argmax(x) != yhat) for x in loso]))
    return dict(yhat=yhat, maxp=maxp, neg_ent=neg_ent, margin=margin, kl=kl,
                contrast=contrast, rho=rho, mu=mu, mu_min=mu_min, agr=agr,
                flip=flip, rev=rev)


def add_scores(df):
    F = pd.DataFrame([feats(r) for _, r in df.iterrows()])
    F['correct'] = (F['yhat'] == df['answer_index'].values).astype(int)
    return F


# ---------------------------------------------------------------- 合成打分
SCHEMES = {
    # 名字: (参与合成的列, 权重)
    'ours':     (['mu', 'agr'], [1, 1]),
    'mu_only':  (['mu'], [1]),
    'agr_only': (['agr'], [1]),
    'rho_only': (['rho'], [1]),
    'mu2':      (['mu', 'agr'], [2, 1]),
    'agr2':     (['mu', 'agr'], [1, 2]),
    'mu_rho':   (['mu', 'rho'], [1, 1]),
}


def norm_stats(cal, col):
    m, s = cal[col].mean(), cal[col].std(ddof=1)
    return m, (s if s > 1e-9 else 1.0)


def build_scores(F, cal_idx, te_idx, scheme='ours'):
    """用校准折的均值方差标准化后加权合成。返回 (cal_score, te_score)。"""
    cols, w = SCHEMES[scheme]
    cal, te = F.iloc[cal_idx], F.iloc[te_idx]
    cs = np.zeros(len(cal))
    ts = np.zeros(len(te))
    for c, wc in zip(cols, w):
        m, s = norm_stats(cal, c)
        cs += wc * (cal[c].values - m) / s
        ts += wc * (te[c].values - m) / s
    tot = float(sum(w))
    return cs / tot, ts / tot


# ---------------------------------------------------------------- 共形阈值
def cp_upper(err, na, gamma):
    """Clopper-Pearson 二项上置信界：na 次作答中 err 次错误。"""
    if na <= 0 or err >= na:
        return 1.0
    return float(beta.ppf(1.0 - gamma, err + 1, na - err))


def choose_tau(score, correct, alpha, delta, grid=40, n_min=15):
    """选择性风险控制：挑覆盖率最大的可行阈值。

    对每个候选 tau，作答集 A = {s >= tau}，条件风险 R = P(错 | 作答)。
    用 Clopper-Pearson 上界检验 R <= alpha；取满足条件的最小 tau。
    网格上共 grid 个假设，每个假设的失败概率压到 delta/grid。
    n_min 是作答集的最小样本量：少于它时二项上界过宽，检验没有意义。
    """
    n = len(score)
    if n == 0:
        return None
    qs = np.unique(np.quantile(score, np.linspace(0.0, 0.97, grid)))
    gamma = delta / max(len(qs), 1)
    # 升序扫描，第一个可行阈值即覆盖率最大者：tau 越小作答集越大，
    # 而可行性（上界 <= alpha）随 tau 增大而单调放松，故最左可行点即最优。
    for tau in qs:
        m = score >= tau
        na = int(m.sum())
        if na < n_min:
            continue
        err = int((1 - correct[m]).sum())
        if cp_upper(err, na, gamma) <= alpha:
            return float(tau)
    return None


def eval_rule(score, correct, tau):
    if tau is None:
        return dict(cov=0.0, risk=float('nan'), n_answer=0, n_error=0)
    m = score >= tau
    na = int(m.sum())
    err = int((1 - correct[m]).sum())
    return dict(cov=float(m.mean()), risk=(err / na if na else float('nan')),
                n_answer=na, n_error=err)


def auc_of(score, correct):
    pos, neg = correct == 1, correct == 0
    if pos.sum() < 2 or neg.sum() < 2:
        return float('nan')
    return float(mannwhitneyu(score[pos], score[neg]).statistic
                 / (pos.sum() * neg.sum()))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', default=os.environ.get('MRAG_RAW_SCORES', 'database/raw/probe_scores.jsonl'))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    df = load(args.scores)
    F = add_scores(df)
    n = len(F)
    print('n =', n, ' full-answer acc =', round(F.correct.mean(), 4), flush=True)

    rng = np.random.default_rng(args.seed)
    fold = np.zeros(n, dtype=int)
    for i, p in enumerate(rng.permutation(n)):
        fold[p] = i % args.folds

    # ---- 1. 单统计量判别力（全样本，仅描述性报告，不参与阈值选择）
    auc_tbl = {}
    for col in ['maxp', 'neg_ent', 'margin', 'kl', 'contrast',
                'rho', 'mu', 'mu_min', 'agr', 'flip', 'rev']:
        auc_tbl[col] = auc_of(F[col].values, F.correct.values)
    auc_tbl['neg_flip'] = auc_of(-F['flip'].values, F.correct.values)
    for scheme in SCHEMES:
        cs, _ = build_scores(F, np.arange(n), np.arange(n), scheme)
        auc_tbl[scheme] = auc_of(cs, F.correct.values)
    print('AUC:', {k: round(v, 3) for k, v in auc_tbl.items()}, flush=True)

    # ---- 2. 风险—覆盖率曲线（各 alpha 下的交叉拟合结果，画图用）
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    delta = 0.10
    methods = ['ours', 'maxp', 'neg_ent', 'margin', 'kl', 'contrast',
               'rho_only', 'mu_only', 'agr_only', 'neg_flip', 'rev']
    main_rows = []
    for a in alphas:
        for meth in methods:
            covs, risks, viol, taus = [], [], [], []
            for f in range(args.folds):
                cal_idx = np.where(fold != f)[0]
                te_idx = np.where(fold == f)[0]
                if meth in SCHEMES:
                    cal_s, te_s = build_scores(F, cal_idx, te_idx, meth)
                else:
                    # 基线用其自身统计量，同样只用校准折估计标准化参数
                    col = 'flip' if meth == 'neg_flip' else meth
                    sign = -1.0 if meth == 'neg_flip' else 1.0
                    m, s = norm_stats(F.iloc[cal_idx], col)
                    cal_s = sign * (F[col].values[cal_idx] - m) / s
                    te_s = sign * (F[col].values[te_idx] - m) / s
                tau = choose_tau(cal_s, F.correct.values[cal_idx], a, delta)
                r = eval_rule(te_s, F.correct.values[te_idx], tau)
                covs.append(r['cov'])
                risks.append(r['risk'])
                viol.append(int(not np.isnan(r['risk']) and r['risk'] > a))
                taus.append(np.nan if tau is None else float(tau))
            row = dict(alpha=a, method=meth,
                       cov_mean=float(np.nanmean(covs)),
                       cov_std=float(np.nanstd(covs)),
                       risk_mean=float(np.nanmean(risks)) if np.any(~np.isnan(risks)) else float('nan'),
                       risk_max=float(np.nanmax(risks)) if np.any(~np.isnan(risks)) else float('nan'),
                       viol_folds=int(np.sum(viol)), n_folds=args.folds,
                       tau_mean=float(np.nanmean(taus)) if np.any(~np.isnan(taus)) else float('nan'))
            main_rows.append(row)
            print(f'a={a:.2f} {meth:9s} cov={row["cov_mean"]:.3f} '
                  f'risk={row["risk_mean"]:.3f} viol={row["viol_folds"]}/{args.folds}',
                  flush=True)
    pd.DataFrame(main_rows).to_csv(os.path.join(OUT, 'main_alpha_sweep.csv'), index=False)

    # ---- 3. 消融：打分合成方式
    abl_rows = []
    for scheme in SCHEMES:
        for a in [0.20, 0.30, 0.40]:
            covs, risks = [], []
            for f in range(args.folds):
                cal_idx = np.where(fold != f)[0]
                te_idx = np.where(fold == f)[0]
                cal_s, te_s = build_scores(F, cal_idx, te_idx, scheme)
                tau = choose_tau(cal_s, F.correct.values[cal_idx], a, delta)
                r = eval_rule(te_s, F.correct.values[te_idx], tau)
                covs.append(r['cov'])
                risks.append(r['risk'])
            abl_rows.append(dict(
                scheme=scheme, alpha=a,
                cov_mean=float(np.nanmean(covs)), cov_std=float(np.nanstd(covs)),
                risk_mean=float(np.nanmean(risks)) if np.any(~np.isnan(risks)) else float('nan')))
            print(f'abl {scheme:9s} a={a:.2f} cov={abl_rows[-1]["cov_mean"]:.3f}', flush=True)
    pd.DataFrame(abl_rows).to_csv(os.path.join(OUT, 'ablation_scheme.csv'), index=False)

    # ---- 4. 检索深度敏感性：在 k 张图的预算下可认证的覆盖率
    # k=5 用完整子集族的 mu+agr；k<5 没有留一干预，改用同预算下的方向性对照
    # 分数（top-k 概率减空集同位置概率），语义是同一件事在更小检索预算下的
    # 近似，用来说明性能随预算的变化趋势。
    depth_rows = []
    for k in KS:
        key = 'full' if k == 5 else f'top{k}'
        yhat_k = np.array([int(np.argmax(P(r, key))) for _, r in df.iterrows()])
        corr_k = (yhat_k == df['answer_index'].values).astype(int)
        for meth in ['ours', 'maxp']:
            for a in [0.35, 0.40, 0.45]:
                covs, risks = [], []
                for f in range(args.folds):
                    cal_idx = np.where(fold != f)[0]
                    te_idx = np.where(fold == f)[0]
                    if meth == 'ours' and k == 5:
                        cal_s, te_s = build_scores(F, cal_idx, te_idx, 'ours')
                    elif meth == 'ours':
                        raw = np.array([float(P(r, key)[yhat_k[i]] - P(r, 'empty')[yhat_k[i]])
                                        for i, (_, r) in enumerate(df.iterrows())])
                        m, s = norm_stats(pd.DataFrame({'v': raw[cal_idx]}), 'v')
                        cal_s, te_s = (raw[cal_idx] - m) / s, (raw[te_idx] - m) / s
                    else:
                        raw = np.array([float(P(r, key)[yhat_k[i]])
                                        for i, (_, r) in enumerate(df.iterrows())])
                        m, s = norm_stats(pd.DataFrame({'v': raw[cal_idx]}), 'v')
                        cal_s, te_s = (raw[cal_idx] - m) / s, (raw[te_idx] - m) / s
                    tau = choose_tau(cal_s, corr_k[cal_idx], a, delta)
                    r = eval_rule(te_s, corr_k[te_idx], tau)
                    covs.append(r['cov'])
                    risks.append(r['risk'])
                depth_rows.append(dict(k=k, method=meth, alpha=a,
                                       cov_mean=float(np.nanmean(covs)),
                                       risk_mean=float(np.nanmean(risks)) if np.any(~np.isnan(risks)) else float('nan'),
                                       acc_mean=float(corr_k.mean())))
        print(f'depth k={k} acc={corr_k.mean():.3f}', flush=True)
    pd.DataFrame(depth_rows).to_csv(os.path.join(OUT, 'depth_sensitivity.csv'), index=False)

    # ---- 5. 逐样本决策 + 显著性检验
    # 交叉拟合后每条查询恰有一次折外决策，据此做 bootstrap 区间与 McNemar 配对检验。
    stats = {'alpha': {}, 'mcnemar': {}, 'perm': {}}
    boot_rng = np.random.default_rng(12345)
    decisions = {}
    for a in [0.30, 0.35, 0.40, 0.45]:
        for meth in ['ours', 'maxp', 'neg_ent', 'margin']:
            ans = np.zeros(n, dtype=int)
            cor = np.zeros(n, dtype=int)
            for f in range(args.folds):
                cal_idx = np.where(fold != f)[0]
                te_idx = np.where(fold == f)[0]
                if meth in SCHEMES:
                    cal_s, te_s = build_scores(F, cal_idx, te_idx, meth)
                else:
                    m, s = norm_stats(F.iloc[cal_idx], meth)
                    cal_s = (F[meth].values[cal_idx] - m) / s
                    te_s = (F[meth].values[te_idx] - m) / s
                tau = choose_tau(cal_s, F.correct.values[cal_idx], a, delta)
                if tau is None:
                    continue
                mt = te_s >= tau
                ans[te_idx[mt]] = 1
                cor[te_idx[mt]] = F.correct.values[te_idx][mt]
            decisions[(a, meth)] = (ans, cor)
            # bootstrap：覆盖率与条件风险的 95% 区间
            covs, risks = [], []
            for _ in range(2000):
                b = boot_rng.integers(0, n, n)
                ab, cb = ans[b], cor[b]
                na = ab.sum()
                covs.append(na / n)
                if na:
                    risks.append(1.0 - cb.sum() / na)
            stats['alpha'][f'{a:.2f}|{meth}'] = dict(
                n=n, answer=int(ans.sum()), correct=int(cor.sum()),
                cov=float(ans.mean()),
                cov_lo=float(np.quantile(covs, 0.025)), cov_hi=float(np.quantile(covs, 0.975)),
                risk=float(1 - cor.sum() / ans.sum()) if ans.sum() else float('nan'),
                risk_lo=float(np.quantile(risks, 0.025)) if risks else float('nan'),
                risk_hi=float(np.quantile(risks, 0.975)) if risks else float('nan'))
        # 与最强基线的配对比较：成功 = 作答且答对
        base = max(['maxp', 'neg_ent', 'margin'],
                   key=lambda m: int((decisions[(a, m)][0] * decisions[(a, m)][1]).sum()))
        a1, c1 = decisions[(a, 'ours')]
        a2, c2 = decisions[(a, base)]
        s1, s2 = a1 * c1, a2 * c2
        b01 = int(((s1 == 0) & (s2 == 1)).sum())
        b10 = int(((s1 == 1) & (s2 == 0)).sum())
        if b01 + b10 > 0:
            from scipy.stats import binomtest
            p = float(binomtest(b10, b01 + b10, 0.5).pvalue)
        else:
            p = 1.0
        stats['mcnemar'][f'{a:.2f}'] = dict(baseline=base, ours_only=b10, base_only=b01,
                                            p=p)
        # 置换检验：覆盖率差值
        d = a1.mean() - a2.mean()
        null = []
        for _ in range(5000):
            sw = boot_rng.random(n) < 0.5
            a1p = np.where(sw, a2, a1)
            a2p = np.where(sw, a1, a2)
            null.append(a1p.mean() - a2p.mean())
        stats['perm'][f'{a:.2f}'] = dict(baseline=base, diff=float(d),
                                         p=float((np.abs(null) >= abs(d)).mean() + 1e-4))

    with open(os.path.join(OUT, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    # α=0.40 的折外决策存盘，供 fig17 使用
    # cor 只在作答样本上有非零值，用于算条件风险；corall 是全样本的对错，
    # 用于比较作答组与弃答组各自的正确率，两者不可混用。
    a40, c40 = decisions[(0.40, 'ours')]
    np.savez(os.path.join(OUT, 'decisions.npz'), ans=a40, cor=c40,
             corall=F.correct.values.astype(int),
             idx=df['idx'].values.astype(int), alpha=0.40)

    # ---- 6. 汇总
    summary = dict(n=n, acc=float(F.correct.mean()), auc=auc_tbl,
                   folds=args.folds, delta=delta, alphas=alphas)
    with open(os.path.join(OUT, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('saved ->', OUT)


if __name__ == '__main__':
    main()
