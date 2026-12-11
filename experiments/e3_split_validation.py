"""E3：独立划分下的覆盖风险保证验证。

审稿意见：论文的五折交叉拟合里，校准与测试虽不重叠，但同一份 1353 条数据
被反复使用，中心保证（式 19/20 的 P(R_test > α) <= δ）从未在真正独立的
随机划分上检验过。

做法：全量 n=1353 上随机不重叠划分 n_cal / n_test，重复 R=200 次；
每次只用校准集选阈值（式 18，δ=0.10，G=40，n_min=15），在测试集上
计算实测条件风险与覆盖率。报告违背率（risk > α 的比例）、覆盖率均值与标准差。

分段统计（pooled）另给一档：把 200 次测试集上的作答样本合并，
算一个总的条件风险，作为“多次重复下的整体校准”参照。

用法：
  ~/visenv/bin/python database/supp/e3_split_validation.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_common as C

SEED = 20261118
REPS = 200
N_CAL_MAIN = 600
N_CAL_GRID = [200, 400, 600, 800, 1000]
SCORES = [('3b', C.RAW)]


def one_split(F, correct, n_cal, alpha, rng):
    """单次随机划分：校准集估计标准化参数并选 tau，测试集评测。

    标准化统计量只用校准集估计（与论文 5 折交叉拟合的口径一致），
    测试集不参与任何估计。
    """
    n = len(F)
    perm = rng.permutation(n)
    cal_idx, te_idx = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
    cal_s, te_s = C.build_scores(F, cal_idx, te_idx, 'ours')
    tau = C.choose_tau(cal_s, correct[cal_idx], alpha)
    r = C.eval_rule(te_s, correct[te_idx], tau)
    # 合并统计：用于 pooled 条件风险
    if tau is None:
        r['n_answer'] = 0
        r['n_error'] = 0
    return tau, r


def run_block(F, correct, n_cal, reps, base_seed):
    """固定 n_cal、扫全部 α。返回按 α 汇总的统计。"""
    n = len(F)
    res = {}
    # 每条 α 用同一批划分，保证 α 之间的比较是配对的
    seeds = np.random.default_rng(base_seed).integers(0, 2**31 - 1, size=reps)
    for a in C.ALPHAS:
        covs, risks, nans, taus = [], [], [], []
        n_none = 0
        tot_ans = tot_err = 0
        for s in seeds:
            rng = np.random.default_rng(int(s))
            tau, r = one_split(F, correct, n_cal, a, rng)
            covs.append(r['cov'])
            risks.append(r['risk'])
            nans.append(r['n_answer'])
            taus.append(np.nan if tau is None else tau)
            tot_ans += r['n_answer']
            tot_err += r['n_error']
            if tau is None:
                n_none += 1
        risks_arr = np.array(risks, dtype=float)
        valid = ~np.isnan(risks_arr)
        # 违背：测试集上有作答且实测风险 > α
        viol = int(np.sum(valid & (risks_arr > a)))
        res[a] = dict(
            alpha=a, n_cal=n_cal, n_test=n - n_cal, reps=reps,
            viol=viol, viol_rate=viol / reps,
            viol_rate_ci_lo=float(_wilson(viol, reps)[0]),
            viol_rate_ci_hi=float(_wilson(viol, reps)[1]),
            none_rate=n_none / reps,
            cov_mean=float(np.mean(covs)),
            cov_std=float(np.std(covs, ddof=1)),
            cov_p05=float(np.quantile(covs, 0.05)),
            cov_p50=float(np.quantile(covs, 0.50)),
            cov_p95=float(np.quantile(covs, 0.95)),
            risk_mean=float(np.nanmean(risks_arr)) if valid.any() else float('nan'),
            risk_std=float(np.nanstd(risks_arr, ddof=1)) if valid.sum() > 1 else float('nan'),
            risk_max=float(np.nanmax(risks_arr)) if valid.any() else float('nan'),
            risk_exceed_amount_mean=float(np.mean(np.clip(risks_arr[valid] - a, 0, None)))
            if valid.any() else 0.0,
            n_answer_mean=float(np.mean(nans)),
            tau_mean=float(np.nanmean(taus)) if np.any(~np.isnan(taus)) else float('nan'),
            # 跨重复合并的条件风险（注意：测试集之间互相重叠，仅作整体校准参照）
            pooled_risk=float(tot_err / tot_ans) if tot_ans else float('nan'),
            pooled_n_answer=int(tot_ans),
        )
    return res


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    rad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - rad) / d), min(1.0, (c + rad) / d)


def main():
    t0 = time.time()
    C.save_json(dict(env=C.env_info(), started=time.strftime('%Y-%m-%d %H:%M:%S')),
                '_e3_env.json')

    full = {}
    grid = {}
    for tag, path in SCORES:
        df = C.load(path)
        F = C.add_scores(df)
        correct = F['correct'].values.astype(int)
        n = len(F)
        print(f'[{tag}] n={n} acc={correct.mean():.4f}', flush=True)

        # 主结果：600 校准 / 753 测试
        res = run_block(F, correct, N_CAL_MAIN, REPS, SEED)
        full[tag] = res
        for a in C.ALPHAS:
            r = res[a]
            print(f'[{tag}] n_cal={N_CAL_MAIN} a={a:.2f} cov={r["cov_mean"]:.3f}'
                  f'±{r["cov_std"]:.3f} risk={r["risk_mean"]:.3f} '
                  f'viol={r["viol"]}/{REPS} ({r["viol_rate"]:.3f}) none={r["none_rate"]:.3f}',
                  flush=True)

        # 校准规模曲线
        g = {}
        for nc in N_CAL_GRID:
            g[nc] = run_block(F, correct, nc, REPS, SEED + nc)
            for a in C.ALPHAS:
                r = g[nc][a]
                print(f'  [{tag}] n_cal={nc:4d} a={a:.2f} cov={r["cov_mean"]:.3f} '
                      f'viol={r["viol_rate"]:.3f} risk={r["risk_mean"]:.3f}', flush=True)
        grid[tag] = g

    out = dict(
        experiment='E3: independent-split validation of the coverage-risk guarantee',
        protocol=dict(delta=C.DELTA, grid=C.GRID, n_min=C.N_MIN, alphas=C.ALPHAS,
                      reps=REPS, seed=SEED, n_main_cal=N_CAL_MAIN,
                      n_main_test=1353 - N_CAL_MAIN, n_grid=N_CAL_GRID,
                      score='ours = equal-weight standardized mu + agreement (same as paper)',
                      note='score normalized on full sample only for threshold search; '
                           'cal/test are disjoint random subsets'),
        n=1353, main=full, cal_size_curve=grid,
        env=C.env_info(),
        runtime_sec=round(time.time() - t0, 1),
    )
    path = C.save_json(out, 'e3_split_validation.json')
    print('saved', path, 'in', out['runtime_sec'], 's')


if __name__ == '__main__':
    main()
