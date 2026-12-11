"""补充实验共用工具。

严格复用 code/analyze.py 与 code/model/conformal.py 的打分与共形校准实现，
不在补充实验里另造一套口径，保证与论文正文里的 0.400 / 0.327 等数字可比。

只读：database/raw/probe_scores.jsonl、database/supp/*.jsonl
只写：database/supp/
"""
import os
import json
import os

import numpy as np
import pandas as pd

SUPP = os.environ.get('MRAG_SUPP', 'database/supp')
RAW = os.environ.get('MRAG_RAW_SCORES', 'database/raw/probe_scores.jsonl')
EPS = 1e-12
DELTA = 0.10
GRID = 40
N_MIN = 15
ALPHAS = [0.30, 0.35, 0.40, 0.45]


# ---------------------------------------------------------------- 读数据
def load(path=RAW):
    rows = [json.loads(l) for l in open(path)]
    return pd.DataFrame(rows)


def P(row, key):
    return np.asarray(row['probs'][key], dtype=float)


# ---------------------------------------------------------------- 候选统计量
# 与 code/analyze.py:feats 逐行一致
def feats(row, k=5):
    key = 'full' if k == 5 else f'top{k}'
    pf = P(row, key)
    p0 = P(row, 'empty')
    yhat = int(np.argmax(pf))
    runup = float(np.sort(pf)[-2])

    kl = float(np.sum(pf * np.log((pf + EPS) / (p0 + EPS))))
    contrast = float(pf[yhat] - P(row, 'rand5')[yhat])
    maxp = float(pf[yhat])
    neg_ent = float(np.sum(pf * np.log(pf + EPS)))
    margin = float(pf[yhat] - runup)

    mu = mu_min = rho = agr = flip = np.nan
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


SCHEMES = {
    'ours':     (['mu', 'agr'], [1, 1]),
    'mu_only':  (['mu'], [1]),
    'agr_only': (['agr'], [1]),
    'rho_only': (['rho'], [1]),
    'mu2':      (['mu', 'agr'], [2, 1]),
    'agr2':     (['mu', 'agr'], [1, 2]),
    'mu_rho':   (['mu', 'rho'], [1, 1]),
}


def norm_stats(cal, col):
    """与 analyze.py 一致：ddof=1，std≈0 时置 1。"""
    m, s = cal[col].mean(), cal[col].std(ddof=1)
    return m, (s if s > 1e-9 else 1.0)


def build_scores(F, cal_idx, te_idx, scheme='ours'):
    """校准折估计标准化参数，两侧共用。返回 (cal_score, te_score)。"""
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
    """Clopper-Pearson 上界；与 conformal.py:cp_upper 一致。"""
    from scipy.stats import beta
    if na <= 0 or err >= na:
        return 1.0
    return float(beta.ppf(1.0 - gamma, err + 1, na - err))


def choose_tau(score, correct, alpha, delta=DELTA, grid=GRID, n_min=N_MIN):
    """式 (18)；与 analyze.py:choose_tau 逐行一致。"""
    n = len(score)
    if n == 0:
        return None
    qs = np.unique(np.quantile(score, np.linspace(0.0, 0.97, grid)))
    gamma = delta / max(len(qs), 1)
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
    from scipy.stats import mannwhitneyu
    score = np.asarray(score, dtype=float)
    correct = np.asarray(correct, dtype=int)
    pos, neg = correct == 1, correct == 0
    if pos.sum() < 2 or neg.sum() < 2:
        return float('nan')
    return float(mannwhitneyu(score[pos], score[neg]).statistic
                 / (pos.sum() * neg.sum()))


# ---------------------------------------------------------------- 交叉拟合
def make_folds(n, folds=5, seed=0):
    """与 analyze.py 相同的折分配：permutation 后取模。"""
    rng = np.random.default_rng(seed)
    fold = np.zeros(n, dtype=int)
    for i, p in enumerate(rng.permutation(n)):
        fold[p] = i % folds
    return fold


def crossfit_sweep(F, score_fn, alphas=ALPHAS, folds=5, seed=0, delta=DELTA):
    """通用 5 折交叉拟合。

    score_fn(cal_idx, te_idx) -> (cal_score, te_score)
    每折在校准折上选阈值，在测试折上评测；同时保留逐折明细供误差棒使用。
    """
    n = len(F)
    fold = make_folds(n, folds, seed)
    y = F['correct'].values
    out = []
    for a in alphas:
        covs, risks, taus, nans = [], [], [], []
        for f in range(folds):
            cal_idx = np.where(fold != f)[0]
            te_idx = np.where(fold == f)[0]
            cs, ts = score_fn(cal_idx, te_idx)
            tau = choose_tau(cs, y[cal_idx], a, delta)
            r = eval_rule(ts, y[te_idx], tau)
            covs.append(r['cov'])
            risks.append(r['risk'])
            taus.append(np.nan if tau is None else float(tau))
            nans.append(r['n_answer'])
        out.append(dict(
            alpha=a,
            cov_mean=float(np.nanmean(covs)),
            cov_std=float(np.nanstd(covs, ddof=1)),
            cov_folds=[float(c) for c in covs],
            risk_mean=float(np.nanmean(risks)) if np.any(~np.isnan(risks)) else float('nan'),
            risk_std=float(np.nanstd(risks, ddof=1)) if np.sum(~np.isnan(risks)) > 1 else float('nan'),
            risk_folds=[None if np.isnan(r) else float(r) for r in risks],
            n_answer_folds=[int(x) for x in nans],
            n_answer_mean=float(np.mean(nans)),
            viol_folds=int(sum(1 for r in risks if not np.isnan(r) and r > a)),
            n_folds=folds,
            tau_mean=float(np.nanmean(taus)) if np.any(~np.isnan(taus)) else float('nan'),
        ))
    return out


def fmt_sweep(rows, label):
    lines = [f'| α | 覆盖率 | 折间 sd | 条件风险 | 折间 sd | 违背折数 | 平均作答题数 |',
             '|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['alpha']:.2f} | {r['cov_mean']:.3f} | {r['cov_std']:.3f} | "
                     f"{r['risk_mean']:.3f} | {r['risk_std']:.3f} | "
                     f"{r['viol_folds']}/{r['n_folds']} | {r['n_answer_mean']:.0f} |")
    return '\n'.join(lines)


def env_info():
    import platform
    import scipy
    import sklearn
    import torch
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=__import__('transformers').__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        if torch.cuda.is_available() else None,
    )
    return info


def save_json(obj, name):
    path = os.path.join(SUPP, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
    return path
