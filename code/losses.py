"""损失与风险量：式 (4)、(5)、(16)。

方法本身没有可训练参数，因此这里实现的不是反向传播的损失，而是
评价与阈值选择所用的三个风险量。三者口径严格区分，混用会让数字对不上：

  selective_loss  式 (5) 的逐样本作答代价，含弃答常数 λ_ab，仅用于部署时的效用比较
  conditional_risk 式 (4)/(16) 的条件错误率，分母是作答数，是本文报告与约束的量
  misclass_rate   全样本误分类率，分母是总数，仅作参考，不参与任何决策
"""
from typing import Optional
import numpy as np


def selective_loss(yhat: np.ndarray, y: np.ndarray, answered: np.ndarray,
                   lambda_ab: float = 0.0) -> np.ndarray:
    """式 (5)：答错记 1，弃答记 λ_ab，答对记 0。"""
    yhat, y = np.asarray(yhat), np.asarray(y)
    answered = np.asarray(answered, dtype=int)
    wrong = (yhat != y).astype(float)
    return answered * wrong + (1 - answered) * lambda_ab


def conditional_risk(yhat: np.ndarray, y: np.ndarray,
                     answered: np.ndarray) -> float:
    """式 (4)/(16)：P(答错 | 作答)。无作答样本时返回 nan。"""
    answered = np.asarray(answered, dtype=int)
    n_ans = int(answered.sum())
    if n_ans == 0:
        return float('nan')
    return float(((np.asarray(yhat) != np.asarray(y))[answered == 1]).mean())


def misclass_rate(yhat: np.ndarray, y: np.ndarray) -> float:
    """全样本误分类率，分母为样本总数。"""
    return float(np.mean(np.asarray(yhat) != np.asarray(y)))


def empirical_risk_upper(err: int, n_ans: int, gamma: float) -> float:
    """式 (17) 的别名，便于在损失层面直接调用。"""
    from model.conformal import cp_upper
    return cp_upper(err, n_ans, gamma)
