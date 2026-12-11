# Evidence Sufficiency Certification for Selective Answering in Multimodal Retrieval-Augmented Generation

**Supplementary material: full discussion of Section 5 and supplementary experiments**

> English | [简体中文](README.zh.md)

This repository provides the full discussion of Section 5 of the paper (condensed to a single paragraph in the main text), the seven groups of supplementary experiments (E1–E6), with their scripts, raw results and notes, and the method sections and appendix that were removed from the main text for length.

**Authors**: Zhichao Li (Informationization Office, Shandong University (Weihai)), Zhen Li (Digital Intelligence Support Research Institute, Shandong University, corresponding author), Ning Wang (China Unicom (Tianjin) Industrial Internet Co., Ltd.), Jie Liu (China Unicom (Tianjin) Industrial Internet Co., Ltd.)

---

## Contents

- [5 Conclusion](#5-conclusion)
- [Method sections moved out of the main text](#method-sections-moved-out-of-the-main-text)
- [Overview of the supplementary experiments](#overview-of-the-supplementary-experiments)
- [E1 LLM judge baseline](#e1-llm-judge-baseline)
- [E2 Learned aggregation baseline](#e2-learned-aggregation-baseline)
- [E3 Verification of the guarantee under independent splits](#e3-verification-of-the-guarantee-under-independent-splits)
- [E4 Reproduction on a second foundation model](#e4-reproduction-on-a-second-foundation-model)
- [E5 Accuracy and confidence stratified by evidence coverage](#e5-accuracy-and-confidence-stratified-by-evidence-coverage)
- [E6 Ties in the discrete values of γ](#e6-ties-in-the-discrete-values-of-γ)
- [Reproduction notes](#reproduction-notes)
- [Appendix (moved from the main text)](#appendix-moved-from-the-main-text)

---

# 5 Conclusion

## 5.1 Discussion of the results

The coverage advantage of this method comes from a specific mechanism, not from tuning. What the three baselines share is that their score is a single statistic on the full set: maximum probability 0.670, negative entropy 0.674, probability margin 0.660, and the three rank the same set of evidence almost identically. Such scores measure *how confident the model is in its full-set answer*, and the model gives high-confidence answers when the evidence is insufficient just as readily. Fig. 12(b) is a ready instance: a set in which only a single image supports the answer has a full-set probability of 0.837, nearly level with the 0.90 of consistent multi-image support, and the answer is wrong.

What lets μ and γ separate these two cases is that they do not read the full-set output but the ten views outside it. The leave-one-out views answer "if any single image is missing, does the conclusion still hold"; the singleton views answer "can one image alone yield the same answer". The former separates "an answer propped up by fragile marginal evidence" from "an answer supported jointly by several images"; the latter separates redundant support from a compositional effect. Both kinds of information are averaged away in the full-set distribution and become visible only by splitting the evidence set and rerunning it.

The ridge densities of Fig. 10 give this mechanism its quantitative form. On the full-set row the medians for correct and incorrect samples are 0.64 and 0.50, clearly overlapping; on the leave-one-out mean row they are 0.57 and 0.44, better separated but only modestly. What really pulls the two classes apart is the shape of the lower tail: incorrect samples have a long tail on the leave-one-out mean extending below 0.2, and the global minimum of μ is −0.45. γ contributes differently, offering a six-level discrete label, with a mean of 0.644 and a median of 0.6 on correct samples against 0.463 and 0.4 on incorrect ones. The two signals, one continuous and one discrete, have a rank correlation of 0.52, and their composite raises the AUC from 0.659 for μ alone and 0.667 for γ alone to 0.691.

The ablation in Section 4.4.2 gives more direct evidence. With a single component the coverage falls from 0.400 to 0.350; equal weighting is 0.004 above the best unequal combination, the latter weighting 2:1, a gap inside the fold-to-fold fluctuation of 0.031, while 1:2 falls to 0.379. The two components are indeed complementary and the weights need not be learned: in a setting with only a few hundred calibration samples, the variance introduced by learning the weights is not worth it.

The three negative results run against expectation and deserve separate reflection. The AUC of KL magnitude, the irrelevant-image control and the leave-one-out flip rate is 0.457, 0.432 and 0.405 respectively, all below chance, refuting the intuition that "the more the evidence changes the model, the more trustworthy the answer". A plausible explanation is that the distribution shift when the model is misled is larger than when it is correctly guided: correct evidence often only nudges an already uncertain distribution slightly towards the correct direction, whereas misleading evidence pushes the distribution violently towards a wrong option. This is consistent with the coverage structure of Section 4.2, where 44.12% of queries have zero coverage and are the easiest to mislead with irrelevant or misleading retrieved images.

The retention rate ρ fails for a different reason. Its AUC is 0.521, close to chance, and its rank correlation with maximum probability is only −0.07 with a median of 0.88, showing that the ratio for the overwhelming majority of samples clusters around 1 and the remaining variation is essentially noise. Numerator and denominator are both dominated by the overall confidence level of the model, and the ratio cancels out the part correlated with correctness. This negative result is retained rather than removed because it shows one thing: **retention in magnitude is not stability in discrimination**. The former looks very much like the latter by construction, but the statistical properties of the two are entirely different.

The measured behaviour of the finite-sample guarantee must be stated honestly. At α=0.45 one fold exceeds the target risk, maximum probability exceeds it in one fold at each of α=0.40 and 0.45, probability margin in one fold at α=0.45, and negative entropy in none at any of the four levels. With δ=0.10 the permitted violation probability is 10%, at most 0.5 folds out of 5, so one fold is still high. The derivation itself is not at fault; the cost comes from cross-fitting: the same data serve as both calibration and test, samples are not independent between folds, and the union bound of Eq. (19), valid for independent samples, underestimates the true conditional risk and overstates the validity of the guarantee. Neither the bootstrap intervals of Table 1 nor the resampling of Section 4.6.3 is an independent verification; the latter shows that with randomly drawn, non-overlapping calibration and test sets the violation rate is 0 for all n≤400 and only slightly above zero at n=800, while at n≤200 the between-fold standard deviation of the coverage is already of the same order as the mean. Strict verification requires a fully independent test set. Section 4.9 closes this gap: on all 1,353 queries, 200 random non-overlapping splits (600 calibration, 753 test) give violation rates between 0 and 0.5% at all four α, with a Clopper-Pearson 95% upper bound of at most 2.8%, clearly below δ=0.10. This shows that neither the derivation nor the implementation is at fault; the single violating fold of Section 4.4.1 should be read as an observation discounted under cross-fitting. The same experiment also exposes a dependency not previously emphasised: coverage is sensitive to calibration size, rising from 0.114 to 0.396 at α=0.40 as n_cal goes from 200 to 1000, while at α=0.30 with n_cal=600, 73.5% of the splits answer not a single query.

## 5.2 Generalization and scope

The preconditions of the method can be compressed into three. Calibration and test samples must be exchangeable, which cannot be tested from data and can only be guaranteed by the collection protocol; the score must be bounded and the threshold determinable from the calibration set, which holds for the construction of this paper; and the candidate answers must be closed, whereas open-ended generation would require replacing the candidate set with a search space, which this paper does not address.

Beyond these three there is one boundary measured empirically. **Point-prediction accuracy sets the floor of the certifiable risk.** Section 4.5 shows that at k=3 the accuracy falls to 0.397, any certification request with α below 0.60 is all but unsolvable, and maximum probability obtains 0.024 only at α=0.45 on a tiny answering set; at k=5 the accuracy is 0.498, coverage is 0.284 at α=0.35 and 0.112 at α=0.30, and at α≤0.25 every method is unsolvable. This boundary is information-theoretic. The accuracy of the answering subset cannot exceed the full-set accuracy, so if the full set is only about half correct, requiring the answering subset to have an error rate below 0.35 means most correct samples must be picked out, and the proportion that can be picked out is limited by discriminative power. The AUC of 0.691 in this paper sits in the same narrow band of 0.66 to 0.67 as the three classical confidence measures, only 0.02 above them, showing that on this data a single full-set statistic can hardly escape that level and set-level information can add only this much. **Expecting a post-processing mechanism to turn 50% accuracy into "most queries answered with 90% confidence" is statistically untenable.**

The scenarios in which the method does not apply can therefore be stated clearly: when the base model's accuracy is close to chance, a certification mechanism can yield only very low coverage; when the retrieval depth is very small (k=2 or 3) and no budget exists for leave-one-out interventions, μ cannot be computed and the directional-control approximation lacks the discriminative power to support certification; and when the answer space is open and the candidate set cannot be enumerated, the distributional construction of Eq. (1) breaks down.

Conversely, the directions in which the method can be extended are also clear. The 2k+2 forward passes grow linearly in k, and at k=20 the 42 passes are still acceptable in long-document settings; we have not measured k>5 because the intervention design of the probe is fixed at five images. Transfer across retrievers is also untested. Mechanistically, a stronger retriever raises the ceiling of both evidence coverage and certifiable coverage, but whether the discriminative power of μ+γ changes with it depends on whether the error pattern changes, which requires an experiment to answer.

## 5.3 Limitations

**First, image resolution is compressed substantially.** The pixel budget per image is capped at 256×28×28, roughly 448×448, so that a batch of six images fits in 16 GB of GPU memory, dropping the per-image visual tokens from the default of more than 1,000 to about 230. The effect of this compression on fine-grained discrimination is substantive: most questions in MRAG-Bench require distinguishing different attributes or states of the same object, and those differences are lost at low resolution. This both lowers the accuracy of the 3B model (0.498) and may lower the ceiling of the discriminative power of μ+γ. The mitigation is to use a model with a more efficient visual encoder, or to use higher resolution on the singleton views and lower resolution on the full-set view, trading an asymmetric budget for precision on the key views.

**Second, there is a single dataset, a single model and a single retriever.** The images of Visual-RAG-ME were unavailable, so cross-dataset validation was cancelled; only Qwen2.5-VL-3B is used; the retriever on MRAG-Bench is the one shipped with the benchmark and was not replaced. The three singletons together constrain external validity. In particular the 3B model is relatively weak, and with a 7B or larger model the composition of the error pattern would change and the relative contributions of μ and γ might differ. Section 4.10 reproduces this on Qwen2.5-VL-7B for the first 500 queries: the composite statistic reaches an AUC of 0.7577, its advantage over the strongest full-set baseline widening from 0.017 on 3B to 0.035, and all three negative results reproduce.

**Third, cross-fitting overstates the validity of the guarantee.** This was explained in Section 5.1. The strict approach is to set aside an independent calibration set and test set; we chose cross-fitting to improve data utilisation because the full set has only 1,353 queries and each costs 7.5 s. The mitigation is to trade a larger sample for an independent split, or to use a bound that accounts for between-fold correlation under cross-fitting.

**Fourth, there is no integration with an end-to-end RAG system.** Evaluation stops at the answer distribution plus the abstention decision; the behaviour after abstention is not connected to a complete question-answering pipeline, and user experience on seeing an abstention is not measured. The abstention cost constant λ_ab of Eq. (5) is never assigned, because the evaluation protocol cares only about conditional risk, not the utility loss of abstaining; in a real deployment this constant must be calibrated per scenario.

**Fifth, the trimming of the subset family is not validated at larger k.** The k+2 trimmed version retaining only μ lowers coverage from 0.400 to 0.350, a relative loss of 12.5%, but this comparison is made at k=5. As k grows the number of leave-one-out subsets increases and μ is estimated more stably, so the relative loss of trimming may shrink or grow; this paper does not measure it.

## 5.4 Conclusion

The problem this paper addresses is that multimodal RAG systems answer as usual when the retrieved evidence is insufficient, while existing evaluation cannot separate a wrong answer from one that should never have been given. Statistics over the 1,353 queries of MRAG-Bench show that only 2.29% have their required evidence fully covered by the top five retrieved images and 44.12% contain no useful evidence at all, and that the system has no perception of this difference.

This paper recasts the gap as a constrained decision problem: maximise coverage subject to a conditional error rate no larger than α on the answering subset. What supports the recasting is a set-level statistic that does not read the full-set output but the ten views obtained by splitting the evidence set and rerunning it. The margin μ on leave-one-out views characterises whether the answer still leads when the evidence is weakened; the agreement rate γ on singleton views characterises whether the answer is jointly supported by several images. The two are standardised, combined with equal weights, and thresholded at a given α by conformal risk control. The whole chain has no trainable parameters and costs 2k+2 forward passes.

The four contributions and their experimental evidence are as follows. The recasting of per-image utility into a set-level criterion is supported by the comparison of discriminative power in Section 4.3: the composite statistic reaches an AUC of 0.691, 0.017 above the strongest full-set baseline, negative entropy at 0.674, and 0.26 above the directional-control version of per-image utility at 0.432. The negative results for KL magnitude and the retention rate are supported by two AUCs of 0.457 and 0.521, near or below chance, showing that sufficiency cannot be reduced to how far the model was pushed. The abstention rule with a finite-sample guarantee is supported by the risk-coverage curve of Section 4.4.1: coverage is 0.400 at α=0.40, 1.08 times the strongest baseline at 0.370, with a paired test at p=0.0072; at α=0.35 the advantage widens to 1.42 times at p<10⁻¹². The measurement is supported by the complete data on 1,353 queries, at a cost of 7.5 s per query and 2.8 hours for the full set.

These numbers must be read at the right scale. A coverage of 40.0% means the system falls silent on six queries in ten, but that silence is grounded: accuracy is 67.3% on the 40.0% that are answered against 38.2% on the 60.0% that are abstained, so on a system that could only answer 49.8% correctly, separating the confident part from the unconfident part is itself a useful output. It must also be admitted that at the operating point α=0.40 the coverage advantage over maximum probability is only 3 percentage points with overlapping bootstrap intervals, which is not a result that can be claimed as significantly better. Asking a 3B model to answer more correctly when the evidence consists only of images whose resolution is compressed to about 230 visual tokens is unrealistic; asking it to state clearly on which questions it is not confident is feasible.

## 5.5 Future work

First, connect abstention to a complete RAG pipeline. This paper stops at the decision and does not address whether an abstention should trigger a second retrieval, fall back to a language-only model, or return a direct "cannot determine"; the three subsequent actions correspond to three cost structures that would affect threshold selection. A concrete experimental design is to run a supplementary retrieval keyed on the query image for the abstained samples, and see what fraction can be recovered and whether the recovered fraction satisfies the same risk constraint.

Second, chain μ+γ with per-image utility. Section 4.8 points out that the two stand in an upstream-downstream relation; we fix K=5 and do not run them in series. There are two ways to chain them: first use utility to trim the candidates from ten to five and then judge, or conversely use the judgement to calibrate the utility ranking. The former can be measured directly; the latter requires a new training objective. This route would also answer a question this paper leaves open: how the ceiling of certifiable coverage moves when K changes.

Third, move the guarantee from cross-fitting to independent splits and study a corrected bound under between-fold correlation. This requires a larger sample or a faster scoring pipeline. One feasible direction is to merge the 12 forward passes into a single batched pass, isolating the views with different attention masks, bringing 7.5 s down to under 2 s, which would make independent splits on the order of 5,000 samples feasible.

---

# Method sections moved out of the main text

The main text removed Section 3.2, positioning of the contribution, for length and compressed the overall framework from three subsections into one paragraph. The full original text of both is preserved here so that readers can check whether the compression removed substantive content. Section numbering follows the numbering before compression.

## 3.2 Positioning of the contribution (original)

The contribution lies in problem reformulation and score construction, with no new architecture and no training. It trains no parameter; instead it extends the output space of multimodal RAG from a single answer to a binary output in which answer and abstention coexist, supported by a certifiable decision rule. The core of this extension is a new set-level statistic, which measures whether the support of the evidence set $S$ for an answer is stable and discriminative rather than the utility of individual elements. This statistic consists of two components rather than a set of interchangeable modules. The choice of the two components is determined by the forms of insufficient evidence to be distinguished. The discriminative margin on leave-one-out views corresponds to "the answer is held up by a single marginal image"; the agreement rate γ on singleton views corresponds to "several images each support it independently"; jointly low values characterise "five images all relevant to the question yet collectively missing the required attribute". The three representative samples of Section 4.4.4 are instances of exactly these three forms.

The difference between this route and per-image scoring can be summed up in one sentence. Per-image scoring answers which image is most useful; this paper answers whether this set of images, taken together, is enough. The former is a ranking problem whose output is an ordered list. The latter is a decision problem whose output is a yes-or-no judgement carrying a risk certificate. The feasible regions of the two problems differ, so neither can be converted into the other by adding a threshold to the ranking score.

## 3.3 Overall framework (original, full version)

The method is a chain of four steps. After the retriever returns an evidence set, the first step constructs a subset family on the set and runs inference over its subsets, obtaining the trajectory of the answer distribution as evidence is removed. The second step extracts two quantities from this trajectory, the lead of the answer on leave-one-out subsets and the proportion of singleton subsets agreeing with the full set. The third step standardises the two and combines them into a sufficiency statistic. The fourth step determines a threshold on the calibration set by conformal risk control; at test time the system answers only if the statistic exceeds it, and abstains otherwise.

The four steps stand in a strict upstream-downstream relation. The subset family determines the resolution of the trajectory, the trajectory determines the estimability of the two quantities, the two quantities determine the discriminative power of the statistic, and the statistic determines the coverage attainable at a given risk. The whole chain has no trainable parameter; the only hyperparameters are the size of the subset family and the weights of the two quantities, the former fixed by retrieval depth and the latter fixed at equal values.

In the direction of data flow, a query image and $k$ evidence images are repeatedly combined in the subset family, each combination produces an $m$-dimensional distribution, and the $|\mathcal{A}(S)|$ distributions merge into a trajectory tensor. The trajectory tensor is reduced twice to two scalars, the two scalars combine into one scalar, and that scalar is compared with the calibrated threshold to output an answer or an abstention.

![Figure 1 Overall framework](figures/fig01_framework.png)

**Fig. 1** draws the four steps as a left-to-right pipeline. The five images returned by the retriever first enter the subset family construction, generating the empty set, the full set, the leave-one-out subsets and the singletons, twelve views in total. Each view undergoes one forward pass, giving the answer distribution on that view, and these merge into a trajectory spanning four stages; two reduction operators turn the trajectory into the discriminative margin μ and the agreement rate γ, which after standardisation are combined with equal weights into the sufficiency score, and finally a decision to answer or abstain is made at the threshold determined on the calibration set. The right side of the figure depicts the three retrieval patterns the method must distinguish. Five images with zero coverage, accounting for 44.12%. Among five images, only one supports the answer alone while three cover it partially, accounting for 53.59%. This figure is the only overall view of the method, and the details of every later section can be located on it.

---

# Overview of the supplementary experiments

Seven groups of supplementary experiments were conducted. All were run on a single NVIDIA RTX 4060 Ti 16 GB, on the full 1,353 queries of MRAG-Bench, with the models Qwen2.5-VL-3B-Instruct and Qwen2.5-VL-7B-Instruct-AWQ.

| Experiment | Content | Key result | Effect on the claims of the paper |
|---|---|---|---|
| E1 | LLM judge baseline (3B / 7B) | Judge AUC 0.6039 / 0.5872, ours 0.6907 | Supports: the one-forward-pass judge route is clearly weaker |
| E2 | Learned aggregation baseline | Full-set features only 0.247, learned μ/γ weights 0.326, joint full-set+μ+γ 0.386, equal weights 0.343 (nested protocol, α=0.40) | Sharpens: equal weights are optimal within the pure scalar family; the increment comes from additional features |
| E3 | Verification of the guarantee under independent splits | 200 non-overlapping splits, violation rate 0–0.5%, Clopper-Pearson upper bound 2.8% | Completes: the central guarantee holds on independent samples |
| E4 | 7B probe reproduction (500 queries) | μ+γ AUC 0.7577, advantage widening from 0.017 to 0.035 | Supports: the conclusions hold across models |
| E5 | Stratification by coverage | n_gt=1 group maxp 0.463, acc 0.284; n_gt=5 group 0.608, 0.516; correlation 0.21 | Corrects: the system does discriminate coverage, but only weakly |
| E6 | Ties in the discrete values of γ | The 0.350 of γ alone drops to 0.223 under a σ/10 perturbation | Corrects: that number is an artefact of ties |

---

# E1 LLM judge baseline

**Question**: Is the coverage advantage obtained by this paper at 12 forward passes per query a better bargain than "asking a multimodal large model directly whether this set of images is enough"?

**Protocol**: One forward pass per query, with the query image, five retrieved images and the four-option question as input; the instruction asks whether the evidence determines a unique answer, with YES / NO output. The log-probability difference of the two tokens is taken as the sufficiency score and fed into exactly the same five-fold conformal protocol as this paper (δ=0.10, G=40, n_min=15).

| Method | Forward passes per query | AUC | α=0.40 coverage | α=0.40 conditional risk | α=0.45 coverage |
|---|---|---|---|---|---|
| Ours, equal-weight μ+γ | 12 | 0.6907 | 0.400 | 0.327 | 0.579 |
| Full-set maximum probability | 1 | 0.6704 | 0.370 | 0.336 | 0.525 |
| LLM judge 3B | 1 | 0.6039 | 0.168 | 0.303 | 0.310 |
| LLM judge 7B | 1 | 0.5872 | 0.089 | 0.362 | 0.344 |

**Cost**: the 3B judge takes 1.30 s per query, 29 minutes for the full set, with a peak GPU memory of 7.77 GB; the 7B judge takes 2.5 hours for the full set.

**Conclusion**: switching to a stronger judge does not close the gap — the AUC of the 7B judge is in fact lower than the 3B (0.5872 against 0.6039), and at α=0.40 only two of five folds can select a feasible threshold. The reason is visible in the score distribution: the 7B model leans towards answering NO, with a mean log-probability difference of −0.789 against 0.188 for the 3B, making it a conservative filter rather than a calibratable score. The gain does not come from running more forward passes (every single-pass method stays below an AUC of 0.67) but from the structure revealed by splitting the evidence set and rerunning it.

**Two limitations retained**: the instruction was not tuned, only one wording and one output format being tried; and a single forward pass gives only the two ends of a binary choice, whereas this paper uses the relative structure of twelve views.

---

# E2 Learned aggregation baseline

**Question**: Are the 2k+2 views merely "another kind of set-level feature", for which a cheap logistic regression would suffice?

**Protocol**: Only the six features freely available on the full-set view (maximum probability, negative entropy, probability margin, top-2 entropy, top-3 margin, normalisation term) are used; a logistic regression is trained on the calibration fold and fed into the same conformal threshold selection. Two further settings are run: learning only the two weights of μ and γ, and a joint regression over the full-set features plus μ and γ. A nested protocol splits each fold 50/50 into fit and calibration to remove optimistic bias.

| Aggregation (α=0.40) | Coverage | Conditional risk |
|---|---|---|
| Equal-weight μ+γ (ours) | 0.343 | 0.297 |
| Learning only the two weights of μ and γ | 0.326 | — |
| Full-set features only | 0.247 | — |
| Full-set features + μ + γ jointly | 0.386 | 0.310 |

**Conclusions**:
1. **Learning only the weights of μ and γ brings no gain** (0.326 against 0.343 for equal weights), so the claim in the main text that the weights need not be learned holds.
2. **Full-set features alone are clearly worse** (0.247 against 0.343), showing that the 2k+2 views genuinely provide information beyond the full-set features and that the guess "merely another kind of set-level feature" does not hold.
3. The gain comes from using the full-set features **together with** μ and γ, not from replacing the set-level statistic. Δ is positive under all five fold-assignment seeds, with a McNemar test at p=6.5e-5.

---

# E3 Verification of the guarantee under independent splits

**Question**: Five-fold cross-fitting makes calibration and test samples non-independent, and the central guarantee of Eq. (19) had never been strictly verified.

**Protocol**: The full 1,353 queries are split at random into non-overlapping calibration and test sets, repeated 200 times. The main protocol uses 600 for calibration and 753 for test, with an additional curve over calibration sizes from 200 to 1000.

| α | Coverage mean±sd | Conditional risk mean | Violations | Violation rate [95% CI] |
|---|---|---|---|---|
| 0.30 | 0.044 ± 0.080 | 0.244 | 1/200 | 0.005 [0.001, 0.028] |
| 0.35 | 0.198 ± 0.113 | 0.255 | 1/200 | 0.005 [0.001, 0.028] |
| 0.40 | 0.336 ± 0.064 | 0.296 | 0/200 | 0.000 [0.000, 0.019] |
| 0.45 | 0.492 ± 0.084 | 0.361 | 1/200 | 0.005 [0.001, 0.028] |

**Conclusion**: The violation rate is between 0 and 0.5% throughout, with a highest Clopper-Pearson 95% upper bound of 2.8%, clearly below δ=0.10. The central guarantee holds when samples do not overlap. At n_cal=1000 the coverage of 0.396 at α=0.40 matches the 0.400 of the five-fold protocol. One detail must be stated: at α=0.30 with n_cal=600, 73.5% of the splits answer not a single test sample, so that level is highly sensitive to calibration size.

---

# E4 Reproduction on a second foundation model

**Question**: Do the conclusions depend on the specific error pattern of Qwen2.5-VL-3B?

**Protocol**: All 16 view probes are rerun on Qwen2.5-VL-7B-Instruct-AWQ for the first 500 queries (AWQ 4-bit, `awq_torch` kernel, about 13.9 s per query, 6,973 s for the 500).

| Statistic | 3B AUC | 7B AUC |
|---|---|---|
| Ours μ+γ | 0.6907 | **0.7577** |
| μ alone | 0.6590 | 0.7375 |
| γ alone | 0.6672 | 0.7043 |
| Maximum probability | 0.6704 | 0.7227 |
| Negative entropy | 0.6741 | 0.7214 |
| Probability margin | 0.6597 | 0.7207 |
| KL magnitude | 0.4574 | 0.3469 |
| Irrelevant-image control | 0.4322 | 0.3853 |

**Conclusion**: On the 7B model the AUC advantage over the strongest full-set baseline widens from 0.017 to 0.035, and all three negative results reproduce. The full-answer accuracy of the 7B model is 0.494, almost identical to the 0.498 of the 3B, showing that accuracy is limited by evidence coverage rather than model capacity. On the risk-coverage side, coverage at α=0.30/0.35/0.40/0.45 is 0.216/0.344/0.418/0.570 at conditional risk 0.178/0.227/0.280/0.357, all below the target.

---

# E5 Accuracy and confidence stratified by evidence coverage

**Question**: The motivation of the paper states that "the system has no perception of the degree of coverage", yet accuracy and confidence were never reported by coverage band.

Grouping by the number of annotated evidence images $n_{\mathrm{gt}}$:

| Group | Count | Accuracy | Mean full-set maximum probability | Mean discriminative margin |
|---|---|---|---|---|
| $n_{\mathrm{gt}}=1$ (at most one useful evidence image) | 102 | 0.284 | 0.463 | 0.214 |
| $n_{\mathrm{gt}}=5$ (complete coverage) | 1251 | 0.516 | 0.608 | 0.386 |

**Conclusion**: The model **does discriminate the degree of coverage, but only weakly**: the gap in maximum probability between the groups is 0.145, with a Spearman correlation of only 0.21. This weakens the claim of "no perception at all", but more accurately identifies the nature of the gap — the problem is not that the model is ignorant of evidence quality, but that this weak sensitivity was never organised into a decision quantity comparable with a threshold and carrying a risk guarantee. The main text has been rewritten accordingly.

---

# E6 Ties in the discrete values of γ

**Question**: In Section 4.4.2 the coverage of the 1:2 weighting (0.379) is higher than either single component (0.350 each), and the non-monotonicity had only a mechanistic explanation and no test.

γ takes only six values; with γ alone many calibration samples share exactly the same score, and the threshold falls in the middle of a tie group. Adding a very small random perturbation of standard deviation $\sigma_\gamma/10$ to γ on the calibration fold and rerunning:

| Scheme | Without perturbation | After perturbation (20 repeats) |
|---|---|---|
| Equal-weight μ+γ | 0.400 | 0.397 ± 0.010 |
| μ:γ = 2:1 | 0.396 | 0.397 ± 0.010 |
| μ:γ = 1:2 | 0.379 | 0.375 ± 0.016 |
| μ alone | 0.350 | 0.350 ± 0.000 |
| γ alone | 0.350 | **0.223 ± 0.037** |

**Conclusion**: The 0.350 of γ alone is an artefact of ties, falling to 0.223 once ties are removed; the 0.375 of 1:2 falls back between equal weights and μ alone, and the non-monotonicity disappears. The main text has been corrected accordingly.

---

# Reproduction notes

| Item | Value |
|---|---|
| Hardware | NVIDIA RTX 4060 Ti 16 GB, 12-core CPU, 31 GB memory |
| Software | Python 3.12.3, PyTorch 2.14.1+cu130, transformers 5.19.0, scikit-learn 1.9.1 |
| Data | MRAG-Bench (ICLR 2025), 1,353 test queries |
| Models | Qwen2.5-VL-3B-Instruct; Qwen2.5-VL-7B-Instruct-AWQ |
| Random seed | Fold assignment seed=0; robustness checks use seeds 0–4 |
| Conformal parameters | δ=0.10, G=40, n_min=15 |

All scripts and raw results are in the `experiments/` directory of this repository. E3, E5 and E6 need no GPU; E1 and E4 need one, taking 30 minutes (3B judge), 2.5 hours (7B judge) and 1.94 hours (7B probe) for the full set.

---

# Appendix (moved from the main text)

The appendix is no longer typeset in the main paper; its full content is archived here. Numbering follows the original.

## Appendix A: Detailed experimental setup

### A.1 Data processing

The 28 parquet shards of MRAG-Bench were checked for the trailing magic number and only complete shards kept, giving 1,353 queries. Images are decoded to RGB at read time; the retrieved list keeps benchmark order and we take the first five without filtering. Flickr30K uses the 1,000 test images with the first of five captions, computing Recall in both directions.

### A.2 Prompt template

The answer distribution is read with a single template:

```text
{question}
A. {option A}
B. {option B}
C. {option C}
D. {option D}
Answer with the single letter of the correct option.
```

Subset views change only the images, not the template; the query image comes first, then evidence images in retrieval order.

### A.3 View construction

Sixteen views are built per query: the empty set, the full set, the reversed full set, the first three, the first two, five leave-one-out subsets, five singletons and one irrelevant-image contrast. The method uses twelve (empty, full, leave-one-out, singleton); the rest serve baselines and the negative-result analysis. The contrast uses the five images of a neighboring sample to subtract the effect whereby any image raises confidence.

### A.4 Numerical parameters

| Parameter | Value | Description |
|---|---|---|
| Retrieval depth k | 5 | The first five images given by the benchmark |
| Number of views | 12 for the method / 16 in total | 2k+2 plus four additional contrast views |
| Fusion weights | 0.5 / 0.5 | Equal weighting of μ and γ |
| Risk level α | 0.05–0.45, main results at 0.35/0.40/0.45 | No feasible threshold below 0.30 |
| Violation probability δ | 0.10 | Union bound for threshold selection |
| Threshold grid G | 40 | Equally spaced quantiles of the calibration scores |
| Minimum number of answers n_min | 15 | Thresholds below this value are excluded from selection |
| Number of cross-fitting folds | 5 | Fixed random seed 0 |
| Image pixel budget | 256×28×28 | About 230 visual tokens per image |
| Batch size | 2 views | 6 images per view, peak GPU memory 13.2 GB |

### A.5 Computational cost

The sixteen views of a query take about 7.5 s and the twelve used by the method about 5.6 s. All 1,353 queries take about 2.8 hours at sixteen views on a single RTX 4060 Ti with 16 GB. Baselines share the same view outputs, so their extra cost is only rescanning the threshold grid, on the order of milliseconds.

## Appendix B: Additional experimental results

### B.1 Empty results at low risk levels

At α≤0.25 no method can select a feasible threshold on the calibration folds. A fold holds about 1,082 queries, four fifths of the data under 5 folds; certifying α=0.25 requires a very low error rate over many answered samples, whereas the full-answer accuracy is only 0.498, so the Clopper-Pearson upper bound cannot fall below 0.25. Fig. 8 keeps these empty rows as a record of insufficient sample size.

### B.2 Calibration set size

Resampling the calibration size from 50 to 800 with 200 random splits per n, coverage rises monotonically: at α=0.40 from 0.014 at n=50 to 0.371 at n=800, at α=0.45 from 0.030 to 0.531, without saturating after 400, while the between-fold standard deviation falls from about 0.15 to 0.05. Violations stay at 0 for n≤400 and appear only at n=800, at 0.025 and 0.030 respectively. Below 200 calibration queries the nominal guarantee is markedly discounted.

### B.3 Fluctuation of the threshold across folds

At α=0.40 the five fold thresholds in standardized units are 0.160, 0.057, 0.203, 0.217 and 0.057, with test-fold coverages of 0.343, 0.435, 0.417, 0.400 and 0.404. The threshold range of 0.160 exceeds the coverage range of 0.092, so thresholds jump while the answered fraction stays stable. Maximum probability has ranges of 0.660 and 0.153, its threshold following the shape of the calibration distribution rather than a stable quantile. Absolute thresholds are therefore not comparable across folds; coverage is.

## Appendix C: Derivation of the union bound

The proof of Eq. (11) proceeds in four steps.

**Step 1: pointwise validity.** For any fixed τ∈𝒯 the Clopper-Pearson bound U(τ) of Eq. (9) satisfies

$$\mathbb{P}\left(R(\tau)\le U(\tau)\right)\ge 1-\frac{\delta}{G},$$

with R(τ) the conditional risk on the test distribution; this needs only exchangeability.

**Step 2: union bound.** Over the G candidate thresholds,

$$\mathbb{P}\left(\exists\,\tau\in\mathcal{T}: R(\tau)>U(\tau)\right)\le\sum_{\tau\in\mathcal{T}}\mathbb{P}\left(R(\tau)>U(\tau)\right)\le G\cdot\frac{\delta}{G}=\delta.$$

**Step 3: selection adds no further failure.** The rule reads only the calibration set, so if all upper bounds hold the selected $\hat{\tau}$ satisfies $R(\hat{\tau})\le U(\hat{\tau})$.

**Step 4: combination.** Since $U(\hat{\tau})\le\alpha$ is the precondition of the rule, on the event of Step 1, $R(g_{\hat{\tau}})\le\alpha$ with probability at least $1-\delta$, which is Eq. (11).

No score-distribution assumption or asymptotic approximation is used. Boundary: cross-fitting reuses the same data for calibration and testing and samples are not independent across folds, so the true conditional risk is underestimated and the guarantee overstated.

## Appendix D: Data and code availability

Both datasets are public. MRAG-Bench was published at ICLR 2025, arXiv:2410.08182, with test shards from the Hugging Face repository; Flickr30K comes from its official release. Qwen2.5-VL-3B-Instruct and both CLIP scales are loaded from public Hugging Face repositories. Code, the raw view scores (`probe_scores.jsonl`, one line of 16 answer distributions per query) and the scripts of all supplementary experiments E1 to E6 are available at https://github.com/data-echo-20/evidence-sufficiency-certification . The same repository holds the full discussion of Section 5, which the main text condenses for space.

### Reproducibility checklist

| Item | Status |
|------|--------|
| Are all hyperparameters explicitly listed? | ✓ Appendix A.4 and `code/config.py` |
| Are results of multiple runs reported (mean ± standard deviation)? | ✓ 5-fold cross-fitting, with between-fold standard deviations reported |
| Are public datasets used? | ✓ MRAG-Bench, Flickr30K |
| Are the dataset sources and access methods explained? | ✓ Section 4.1 and Appendix D |
| Is the hardware environment (CPU/GPU model, GPU memory) explained? | ✓ Section 4.1 and Appendix A.5 |
| Are the software frameworks and versions specified? | ✓ Section 4.1 and `code/requirements.txt` |
| Is the random seed fixed? | ✓ `config.SEED = 0` |
| Are the definitions and computations of the evaluation metrics specified? | ✓ Eq. (2) in Section 3.1 |
| Will the code be released with a link? | ✓ https://github.com/data-echo-20/evidence-sufficiency-certification |
