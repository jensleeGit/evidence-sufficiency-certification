# 证据充分性认证：面向多模态检索增强生成的选择性回答

**补充材料：第 5 章完整讨论与补充实验**

> 本仓库提供论文第 5 章的完整讨论（正文因篇幅限制压缩为一段），
> 以及为回应审稿意见补充的七组实验（E1–E6）的脚本、原始结果与说明，并保留了正文因篇幅删去的方法章节与附录全文。

**论文作者**：李智超（山东大学 威海 信息化工作办公室）、李振（山东大学 数智化支撑研究院，通信作者）、王宁（联通（天津）产业互联网有限公司）、刘杰（联通（天津）产业互联网有限公司）

**Authors**: Zhichao Li, Zhen Li (corresponding author), Ning Wang, Jie Liu

---

## 目录

- [第 5 章 完整讨论](#第-5-章-完整讨论)
- [从正文移出的方法章节](#从正文移出的方法章节)
- [补充实验概览](#补充实验概览)
- [E1 LLM 裁判基线](#e1-llm-裁判基线)
- [E2 学习式聚合基线](#e2-学习式聚合基线)
- [E3 独立划分下的保证验证](#e3-独立划分下的保证验证)
- [E4 第二个基础模型复现](#e4-第二个基础模型复现)
- [E5 按证据覆盖分层的准确率与置信度](#e5-按证据覆盖分层)
- [E6 γ 离散取值的并列处理](#e6-γ-离散取值的并列处理)
- [复现说明](#复现说明)
- [附录（正文已移出）](#附录正文已移出)

---

# 5 结论

## 5.1 结果讨论

本文方法的覆盖率优势来自一个具体机制，而不是调参。三个基线的共同点是分数都由全集上的一个统计量构成，即最大概率 0.670、负熵 0.674、概率间隔 0.660，三者对同一组证据给出的排序几乎一致。这类分数衡量的是“模型对全集答案有多确定”，而模型在证据不足时同样会给出高置信度的答案。图 12(b) 就是现成例证：一组图里只有单张支撑，全集概率 0.837，与多图一致支撑的 0.90 几乎同档，答案却是错的。

μ 与 γ 之所以能把这两类分开，是因为它们不读全集的输出，而读全集之外的十个视图。留一视图回答“缺少任何一张，结论是否还站得住”，单图视图回答“单独一张能不能推出同一个答案”。前者区分“答案由脆弱的边缘证据撑着”与“由多张图共同支撑”，后者区分冗余支撑与组合效应。这两类信息在全集分布里被平均掉了，只有把证据集合拆开重跑才能看到。

图 10 的脊线密度给出这一机制的量化形态。全集一行答对与答错的中位数分别是 0.64 与 0.50，重叠明显；留一均值一行是 0.57 与 0.44，分离度提高但幅度有限。真正把两类拉开的是分布下尾的形态差异，答错样本在留一均值上有一条拖到 0.2 以下的长尾，μ 的全局最小值实测为 −0.45。γ 的贡献方式不同，它提供的是一个六档离散标签，答对样本的均值 0.644、中位数 0.6，答错样本是 0.463 与 0.4。两个信号一连续一离散，秩相关 0.52，合成后 AUC 从 μ 单独的 0.659、γ 单独的 0.667 提到 0.691。

4.4.2 节的消融给出更直接的证据。只用一个分量时覆盖率从 0.400 降到 0.350；等权比最优的非等权组合高 0.004，后者按 2:1 配权，差距在折间波动 0.031 之内，1:2 则降到 0.379。两分量确实互补，权重不需要学习：在只有几百条校准样本的场景里，学习权重带来的方差不值得。

三个负结果与预期相反，值得单独反思。KL 幅度、无关图对照、留一翻转率的 AUC 分别是 0.457、0.432、0.405，全部低于随机，推翻了“证据让模型改变得越多，答案越可信”这一直觉。合理的解释是模型被误导时的分布偏移比被正确引导时更大：正确证据往往只是把本就不确定的分布轻微推向正确方向，误导性证据则会把分布猛烈地推向错误选项。这与 4.2 节的覆盖率结构一致，44.12% 的查询零覆盖，最容易被无关或误导性的检索图带偏。

保留率 ρ 的失效机制不同。它的 AUC 0.521，接近随机，与最大概率的秩相关只有 −0.07，中位数 0.88，说明绝大多数样本的比值聚集在 1 附近，剩余变化基本是噪声。分子分母同受模型整体置信水平支配，比值把与正确性相关的部分抵消掉了。保留这个负结果而不是删掉它，是因为它说明了一件事：**幅度上的保留不等于判别上的稳定**，前者的构造看起来很像后者，但两者的统计性质完全不同。

有限样本保证的实测表现需要如实交代。本文在 α=0.45 时有 1 个折的实测风险超过目标值，最大概率在 α=0.40 与 0.45 各有 1 折超出，概率间隔在 α=0.45 有 1 折，负熵四个水平都没有。δ=0.10 允许的违背概率是 10%，5 折中最多 0.5 折，1 折仍然偏高。推导本身没有错，代价来自交叉拟合：同一批数据既作校准又作测试，折与折之间的样本不独立，式 (19) 的并界在独立样本上成立，在交叉拟合下会低估真实条件风险、使保证的有效性被高估。表 1 的 bootstrap 区间与 4.6.3 节的重采样都不是独立验证，后者显示校准集与测试集随机且不重叠时，n≤400 的违反率全为 0，只有 n=800 时略高于零，但 n≤200 时覆盖率的折间标准差已与均值同量级。严格的验证需要一个完全独立的测试集。4.9 节补上了这一环：在全量 1353 条上做 200 次随机不重叠划分（600 校准、753 测试），四个 α 下的违背率落在 0 到 0.5% 之间，Clopper-Pearson 95% 上界最高 2.8%，均明显低于 δ=0.10。这说明推导与实现都没有问题；4.4.1 节那一折违背应读作交叉拟合下被打了折扣的观察。同一组实验也暴露出一个此前未被强调的依赖：覆盖率对校准规模敏感，n_cal 从 200 增到 1000 时 α=0.40 的覆盖率从 0.114 升到 0.396，α=0.30 在 n_cal=600 时有 73.5% 的划分一条都不作答。

## 5.2 泛化性与适用边界

方法的适用前提可以压成三条。校准样本与测试样本必须可交换，这条无法从数据检验，只能靠采集协议保证；分数必须有界且阈值可由校准集确定，这条在本文的构造下成立；候选答案必须封闭，开放式生成需要把候选集换成一个搜索空间，本文没有处理。

在这三条之外，还有一条实测出来的边界。**点预测准确率决定了可认证的风险下限。**4.5 节显示 k=3 时准确率降到 0.397，任何 α 低于 0.60 的认证请求都近乎无解，最大概率仅在 α=0.45 上靠极小作答题拿到 0.024；k=5 时准确率 0.498，α=0.35 的覆盖率 0.284，α=0.30 降到 0.112，α≤0.25 时所有方法都无解。这条边界是信息论意义上的。作答子集的正确率不可能超过全集正确率，若全集只有约一半的正确率，要求作答子集的错误率低于 0.35 就意味着必须挑出大部分答对的样本，而能挑出的比例受判别力限制。本文的 AUC 0.691 与三个经典置信度同处 0.66 到 0.67 的窄带，只高出 0.02，说明在这批数据上单个全集统计量已很难大幅脱离这一水平，集合级信息能补上的也只有这一截。**指望用一个后处理机制把 50% 的准确率变成“大部分查询都能以 90% 把握作答”，在统计上不成立。**

方法不适用的场景因此可以写清楚：基础模型准确率接近随机时，认证机制只能给出极低的覆盖率；检索深度很小（如 k=2 或 k=3）且没有留一干预的预算时，μ 无法计算，方向性对照的近似判别力不足以支撑认证；答案空间开放、候选集不可枚举时，式 (1) 的分布构造失效。

反过来，方法有扩展余地的方向也清楚。2k+2 次前向按 k 线性增长，k=20 时 42 次在长文档场景下仍可接受；我们没有实测 k>5，因为探针的干预设计固定在 5 张。跨检索器迁移也没有测。从机制上看，检索器变强会提高证据覆盖率与可认证覆盖率的上限，但 μ+γ 的判别力是否随之变化取决于错误模式是否改变，需要实验回答。

## 5.3 局限性

**第一，图像分辨率被大幅压缩。** 每张图的像素上限设为 256×28×28，约合 448×448，是为了让 6 图一批装入 16 GB 显存，单图视觉 token 从默认的 1000 个以上降到约 230 个。这个压缩对细粒度判别的影响是实质性的：MRAG-Bench 的多数问题需要区分同一物体的不同属性或状态，低分辨率下这些差异会丢失。这既压低了 3B 模型的准确率（0.498），也可能压低了 μ+γ 的判别力上限。缓解方向是换用视觉编码更高效的模型，或在单图视图上用更高分辨率、在全集视图上用低分辨率，用非对称预算换取关键视图的精度。

**第二，只有单数据集、单模型、单检索器。** Visual-RAG-ME 的图像不可得，跨数据集验证取消；模型只用 Qwen2.5-VL-3B 一个；检索器在 MRAG-Bench 上是基准自带的，本文没有替换。三个单叠加，使结论的外部效度受限。特别是 3B 模型能力较弱，换用 7B 或更大模型后误差模式的构成会变，μ 与 γ 的相对贡献可能不同。4.10 节在 Qwen2.5-VL-7B 上前 500 条做了这一复现：合成统计量 AUC 0.7577，相对最强全集基线的优势从 3B 的 0.017 扩大到 0.035，三个负结果全部重现。

**第三，交叉拟合使保证的有效性被高估。** 已在 5.1 节说明。严格做法是划出独立的校准集与测试集，我们因为全量只有 1353 条、且单条耗时 7.5 s，选择了交叉拟合以提高数据利用率。缓解方向是用更大的样本量换取独立划分，或者在交叉拟合下改用考虑折间相关的界。

**第四，没有与端到端的 RAG 系统对接。** 评测止于答案分布加弃答决策，没有把弃答后的行为接进完整的问答流程，也没有测用户在看到弃答时的体验。式 (5) 的弃答代价常数 λ_ab 从未赋值，因为评测协议只关心条件风险，不关心弃答的效用损失；真实部署中这个常数需要按场景标定。

**第五，子集族的裁剪没有在更大 k 上验证。** 只保留 μ 的 k+2 裁剪版会把覆盖率从 0.400 降到 0.350，相对损失 12.5%，但这一比较是在 k=5 上做的。k 增大后留一子集数量增加、μ 的估计更稳，裁剪的相对损失可能变小也可能变大，本文没有实测。

## 5.4 结论

本文处理的问题是，多模态 RAG 系统在检索证据不足时仍然照常作答，而现有评价方式无法把答错了与本不该答区分开。对 MRAG-Bench 1353 条查询的统计显示，前 5 张检索图完整覆盖所需证据的只有 2.29%，一张有效证据都没有的占 44.12%，系统对这一差别没有任何感知。

本文把这个缺口改写成一个带约束的决策问题，即在作答子集的条件错误率不超过 α 的前提下最大化覆盖率。支撑这个改写的是一个集合级统计量，它不读全集的输出，而读把证据集合拆开重跑后得到的十个视图。留一视图上的判别间隔 μ 刻画答案在证据被削弱时是否仍然领先，单图视图上的一致率 γ 刻画答案是否由多张图共同支撑，两者标准化后等权合成，再用共形风险控制在给定 α 下选出阈值。整条链路没有可训练参数，代价是 2k+2 次前向。

四条贡献与对应的实验证据如下。把逐图效用改写成集合级判据，由 4.3 节的判别力对比支撑：合成统计量 AUC 0.691，比最强的全集基线负熵 0.674 高 0.017，比逐图效用的方向性对照版本 0.432 高 0.26。KL 幅度与保留率的负结果，由 0.457 与 0.521 两个接近或低于随机的 AUC 支撑，说明充分性不能被简化为模型被推动了多大。带有限样本保证的弃答规则，由 4.4.1 节的风险—覆盖率曲线支撑：α=0.40 时覆盖率 0.400，是最强基线 0.370 的 1.08 倍，配对检验 p=0.0072；α=0.35 时优势扩大到 1.42 倍，p<10⁻¹²。实测这一条由 1353 条查询上的完整数据支撑，代价是每条 7.5 s、全量 2.8 小时。

这些数字需要在正确的尺度上读。40.0% 的覆盖率意味着系统在六成查询上选择沉默，但这个沉默是有依据的：被作答的 40.0% 上准确率 67.3%，被弃答的 60.0% 上只有 38.2%。在一个本来只能答对 49.8% 的系统上，把有把握与没把握的部分分开，本身就是有用的输出。同时也要承认，在 α=0.40 这个工作点上，本文相对最大概率的覆盖率优势只有 3 个百分点，两者的 bootstrap 区间重叠，这不是一个可以宣称显著优于的结果。要求一个 3B 模型在证据只有图片、分辨率还被压缩到约 230 个视觉 token 的条件下答对更多，是不现实的；要求它说清楚自己在哪些问题上没有把握，是可行的。

## 5.5 未来工作

第一，把弃答接进完整的 RAG 流程。本文止于决策，没有处理弃答之后是触发二次检索、降级到纯语言模型作答，还是直接返回无法确定，这三种后续动作对应三种代价结构，会影响阈值选取。一个具体的实验设计是，在弃答样本上用以查询图为检索键的补充检索，看补充后的证据覆盖率能否救回一部分样本，以及救回的部分是否满足同一个风险约束。

第二，把 μ+γ 与逐图效用串起来。4.8 节指出两者是上下游关系，我们固定 K=5，没有串。串法有两种：先用效用把候选从 10 张裁到 5 张再作判断，或反过来用判断结果校准效用排序。前者可以直接测，后者需要新的训练目标。这条路线还能回答本文没答的问题：当 K 变化时，可认证覆盖率的上限如何移动。

第三，把保证从交叉拟合移到独立划分，并研究折间相关下的修正界。这需要更大的样本量，或者一个更快的打分流程。一个可行的方向是把 12 次前向合并成一次批处理前向，用不同的 attention mask 隔离各视图，把 7.5 s 压到 2 s 以内，这样 5000 条量级的独立划分就可行了。

---

---

# 从正文移出的方法章节

正文因篇幅限制删去了 3.2 创新点定位一节，并把总体框架由三小节压缩为一段。两处的完整原文一并保留在这里，
供审稿人核对正文改动是否删掉了实质内容。章节编号沿用压缩前的编号。

## 3.2 创新点定位（原文）

本文的创新落在问题改写与分数构造两个层面，不涉及新的网络结构或训练范式。它没有训练任何参数，而是把多模态 RAG 的输出空间从单一答案扩展为答案与弃答并存的二元输出，并给出一个可认证的决策规则。支撑这一扩展的核心是一个新的集合级统计量，它度量证据集合 $S$ 对答案的支持是否稳定、是否具有判别性，而不是度量集合中单个元素的效用高低。这个统计量由两个分量构成，而不是一组可替换的模块。两个分量的选择由要区分的证据不足形态决定。留一视图上的判别间隔对应“答案只靠一张边缘图撑着”，单图视图上的一致率 γ 对应“多张图各自独立支撑”，两者的低值共同刻画“五张图都与问题相关却集体遗漏所需属性”。4.4.4 节的三条代表样本正是这三类形态的实例。

这条路线与逐图打分的差别可以用一句话概括。逐图打分回答的是哪张图最有用，本文回答的是这组图合起来够不够。前者是排序问题，输出是一个有序列表。后者是决策问题，输出是一个带风险证书的是非判断。两个问题的可行域不同，因而不能通过给排序分数加一个阈值来互相转化。

## 3.3 总体框架（原文，完整版）

方法按四个步骤串联。检索器返回证据集合后，第一步在集合上构造一个子集族，用模型对这些子集逐一推理，得到答案分布在证据被移除时的变化轨迹。第二步从这条轨迹中提取两个量，即答案在留一子集上的领先幅度，以及单图子集与全集结论的一致比例。第三步把两个量标准化后合成为一个充分性统计量。第四步在校准集上按共形风险控制确定阈值，测试时统计量超过阈值才作答，否则弃答。

四个步骤之间是严格的上下游关系。子集族决定了轨迹的分辨率，轨迹决定了两个量的可估计性，两个量决定了统计量的判别力，统计量决定了在给定风险下能达到的覆盖率。整条链路没有可训练参数，唯一的超参数是子集族的大小与两个量的权重，前者由检索深度决定，后者固定为等权。

数据流向上，一张查询图与 $k$ 张证据图先在子集族中被反复组合，每组组合产生一个 $m$ 维分布，$|\mathcal{A}(S)|$ 个分布汇成轨迹张量。轨迹张量经两次归约得到两个标量，两个标量合成一个标量，再与校准得到的阈值比较，输出答案或弃答。

## 3.2 Positioning of the Contribution (original English)

The contribution lies in problem reformulation and score construction, with no new architecture and no training. It extends the output space of multimodal RAG from a single answer to a binary output in which answer and abstention coexist, supported by a set-level statistic that measures whether the support of $S$ for an answer is stable and discriminative rather than the utility of individual elements. The two components follow the forms of insufficiency to be distinguished: the margin on leave-one-out views covers an answer held up by a single marginal image, the agreement rate on singleton views covers independent support by several images, and jointly low values cover relevant images that collectively miss the attribute.

## 3.3 Overall Framework (original English)

The method is a chain of four steps. A subset family is constructed on the retrieved evidence set and inference is run over its subsets, giving the trajectory of the answer distribution as evidence is removed. Two quantities are extracted from this trajectory, the lead of the answer on leave-one-out subsets and the proportion of singleton subsets agreeing with the full set. The two are standardised and combined into a sufficiency statistic. A threshold is determined on the calibration set by conformal risk control, and at test time the system answers only if the statistic exceeds it. The steps stand in a strict upstream-downstream relation, from the family through the trajectory and the statistic to the coverage attainable at a given risk. The only hyperparameters are the family size, fixed by retrieval depth, and the weights, fixed at equal values.

---

# 补充实验概览

为回应审稿意见，我们补充了七组实验。全部在单卡 NVIDIA RTX 4060 Ti 16 GB 上完成，
数据集为 MRAG-Bench 全量 1353 条查询，模型为 Qwen2.5-VL-3B-Instruct 与 Qwen2.5-VL-7B-Instruct-AWQ。

| 实验 | 内容 | 关键结果 | 对论文主张的影响 |
|---|---|---|---|
| E1 | LLM 裁判基线（3B / 7B） | 裁判 AUC 0.6039 / 0.5872，本文 0.6907 | 支持：一次前向的裁判路线显著更弱 |
| E2 | 学习式聚合基线 | 仅全集特征 0.247，学 μ/γ 权重 0.326，全集+μ+γ 联合 0.386，等权 0.343（嵌套协议，α=0.40） | 精确化：等权在纯标量族内最优，增量来自额外特征 |
| E3 | 独立划分保证验证 | 200 次不重叠划分，违背率 0–0.5%，CP 上界 2.8% | 补上：中心保证在独立样本下成立 |
| E4 | 7B 探针复现（500 条） | μ+γ AUC 0.7577，优势从 0.017 扩大到 0.035 | 支持：结论跨模型成立 |
| E5 | 按覆盖分层 | n_gt=1 组 maxp 0.463、acc 0.284；n_gt=5 组 0.608、0.516；相关 0.21 | 修正：系统对覆盖「有区分但很弱」 |
| E6 | γ 并列处理 | 仅 γ 的 0.350 在 σ/10 扰动后降到 0.223 | 修正：该数字是并列造成的假象 |

---

# E1 LLM 裁判基线

**问题**：本文用每查询 12 次前向换来覆盖率优势，是否比「让多模态大模型直接判断这组图够不够」更划算？

**协议**：对每条查询做一次前向，输入为查询图 + 5 张检索图 + 四选项问题，
指令要求判断证据能否确定答案，输出 YES / NO。取两个 token 的对数概率之差作为充分性分数，
送入与本文完全相同的五折共形协议（δ=0.10，G=40，n_min=15）。

| 方法 | 每查询前向 | AUC | α=0.40 覆盖率 | α=0.40 条件风险 | α=0.45 覆盖率 |
|---|---|---|---|---|---|
| 本文 μ+γ 等权 | 12 | 0.6907 | 0.400 | 0.327 | 0.579 |
| 全集最大概率 | 1 | 0.6704 | 0.370 | 0.336 | 0.525 |
| LLM 裁判 3B | 1 | 0.6039 | 0.168 | 0.303 | 0.310 |
| LLM 裁判 7B | 1 | 0.5872 | 0.089 | 0.362 | 0.344 |

**成本**：3B 裁判单条 1.30 s、全量 29 分钟、显存峰值 7.77 GB；7B 裁判全量 2.5 小时。

**结论**：换成更强的裁判并不能缩小差距——7B 的 AUC 反而比 3B 更低（0.5872 对 0.6039），
α=0.40 时五折中只有两折能选出可行阈值。原因从分数分布可见：7B 更倾向回答 NO，
平均对数概率差为 −0.789（3B 为 0.188），因此它更像一个保守过滤器，而非可校准的分数。
增益不来自多跑几次前向（所有单次前向方法 AUC 均低于 0.67），而来自把证据集合拆开重跑后显现的结构。

**保留的两项限制**：指令未调优，只试了一种措辞与一种输出格式；单次前向只给出二选一的两端，
而本文使用 12 个视图的相对结构。

---

# E2 学习式聚合基线

**问题**：2k+2 个视图是否只是「另一种集合级特征」，一个廉价的逻辑回归就够了？

**协议**：只用全集视图可免费得到的六个特征（最大概率、负熵、概率间隔、top2 熵、top3 间隔、归一化项），
在校准折上训练逻辑回归，送入同一套共形阈值选择。另设两档：只学 μ 与 γ 两个权重；
以及全集特征 + μ + γ 联合回归。采用嵌套协议（每折再切 50/50 做 fit 与 cal）消除乐观偏置。

| 聚合方式（α=0.40） | 覆盖率 | 条件风险 |
|---|---|---|
| 等权 μ+γ（本文） | 0.343 | 0.297 |
| 只学 μ、γ 两个权重 | 0.326 | — |
| 仅全集特征 | 0.247 | — |
| 全集特征 + μ + γ 联合 | 0.386 | 0.310 |

**结论**：
1. **只学 μ 与 γ 的权重没有收益**（0.326 对等权 0.343），正文「权重不需要学习」这一论断成立。
2. **仅用全集特征明显更差**（0.247 对 0.343），说明 2k+2 个视图确实提供了全集特征之外的信息，
   「只是另一种集合级特征」的猜测不成立。
3. 收益来自把全集特征与 μ、γ **一起**使用，而非替代集合级统计量。
   五个折分配种子下 Δ 均为正，McNemar 检验 p=6.5e-5。

---

# E3 独立划分下的保证验证

**问题**：五折交叉拟合使校准与测试样本不独立，式 (19) 的中心保证从未被严格验证。

**协议**：全量 1353 条随机划分为不重叠的校准集与测试集，重复 200 次。
主协议为 600 校准 / 753 测试，另做校准规模 200–1000 的曲线。

| α | 覆盖率 均值±sd | 条件风险 均值 | 违背次数 | 违背率 [95% CI] |
|---|---|---|---|---|
| 0.30 | 0.044 ± 0.080 | 0.244 | 1/200 | 0.005 [0.001, 0.028] |
| 0.35 | 0.198 ± 0.113 | 0.255 | 1/200 | 0.005 [0.001, 0.028] |
| 0.40 | 0.336 ± 0.064 | 0.296 | 0/200 | 0.000 [0.000, 0.019] |
| 0.45 | 0.492 ± 0.084 | 0.361 | 1/200 | 0.005 [0.001, 0.028] |

**结论**：违背率全部在 0–0.5% 之间，Clopper-Pearson 95% 上界最高 2.8%，明显低于 δ=0.10。
中心保证在样本不重叠条件下成立。n_cal=1000 时 α=0.40 的覆盖率 0.396，与五折协议的 0.400 吻合。
一个必须说明的细节：α=0.30 一档在 n_cal=600 时有 73.5% 的划分在测试集上一条都不作答，
该档对校准规模高度敏感。

---

# E4 第二个基础模型复现

**问题**：结论是否依赖 Qwen2.5-VL-3B 的具体错误模式？

**协议**：在 Qwen2.5-VL-7B-Instruct-AWQ 上重跑全部 16 个视图的探针，取前 500 条查询
（AWQ 4-bit，`awq_torch` 内核，单条约 13.9 s，500 条共 6973 s）。

| 统计量 | 3B AUC | 7B AUC |
|---|---|---|
| 本文 μ+γ | 0.6907 | **0.7577** |
| μ 单独 | 0.6590 | 0.7375 |
| γ 单独 | 0.6672 | 0.7043 |
| 最大概率 | 0.6704 | 0.7227 |
| 负熵 | 0.6741 | 0.7214 |
| 概率间隔 | 0.6597 | 0.7207 |
| KL 幅度 | 0.4574 | 0.3469 |
| 无关图对照 | 0.4322 | 0.3853 |

**结论**：7B 上本文相对最强全集基线的 AUC 优势从 0.017 扩大到 0.035；三个负结果全部重现。
7B 的全答案准确率 0.494 与 3B 的 0.498 几乎相同，说明准确率受证据覆盖限制而非模型能力。
风险—覆盖率方面，α=0.30/0.35/0.40/0.45 的覆盖率为 0.216/0.344/0.418/0.570，
条件风险 0.178/0.227/0.280/0.357，全部低于目标值。

---

# E5 按证据覆盖分层

**问题**：论文的动机称「系统对覆盖程度毫无感知」，但从未按覆盖分档报告准确率或置信度。

按标注证据图数量 $n_{\mathrm{gt}}$ 分组：

| 分组 | 条数 | 准确率 | 全集最大概率均值 | 判别间隔均值 |
|---|---|---|---|---|
| $n_{\mathrm{gt}}=1$（至多一张有效证据） | 102 | 0.284 | 0.463 | 0.214 |
| $n_{\mathrm{gt}}=5$（完整覆盖） | 1251 | 0.516 | 0.608 | 0.386 |

**结论**：模型对覆盖程度**有区分，但很弱**：两组最大概率差 0.145，Spearman 相关仅 0.21。
这削弱了「完全没有感知」的说法，但更准确地指出了缺口的性质——
问题不是模型对证据质量一无所知，而是这种微弱的敏感性从未被整理成可与阈值比较、
并附带风险保证的决策量。正文已据此改写。

---

# E6 γ 离散取值的并列处理

**问题**：§4.4.2 中 1:2 加权的覆盖率（0.379）高于两个单分量（各 0.350），
非单调性只有机制解释、没有检验。

γ 只有六档取值，仅用 γ 时校准折上有大量样本分数完全相同，阈值落在并列样本中间。
在校准折的 γ 上加入标准差为 $\sigma_\gamma/10$ 的极小随机扰动后重跑：

| 方案 | 无扰动 | 扰动后（20 次重复） |
|---|---|---|
| 等权 μ+γ | 0.400 | 0.397 ± 0.010 |
| μ:γ = 2:1 | 0.396 | 0.397 ± 0.010 |
| μ:γ = 1:2 | 0.379 | 0.375 ± 0.016 |
| 仅 μ | 0.350 | 0.350 ± 0.000 |
| 仅 γ | 0.350 | **0.223 ± 0.037** |

**结论**：仅 γ 的 0.350 是并列造成的假象，去掉并列后降到 0.223；
1:2 的 0.375 落回等权与仅 μ 之间，非单调性消失。正文已据此更正。

---

# 复现说明

| 项 | 值 |
|---|---|
| 硬件 | NVIDIA RTX 4060 Ti 16 GB，12 核 CPU，31 GB 内存 |
| 软件 | Python 3.12.3，PyTorch 2.14.1+cu130，transformers 5.19.0，scikit-learn 1.9.1 |
| 数据 | MRAG-Bench（ICLR 2025），1353 条测试查询 |
| 模型 | Qwen2.5-VL-3B-Instruct；Qwen2.5-VL-7B-Instruct-AWQ |
| 随机种子 | 折分配 seed=0；稳健性检验用 seed 0–4 |
| 共形参数 | δ=0.10，G=40，n_min=15 |

所有脚本与原始结果见本仓库 `experiments/` 目录。E3、E5、E6 不需要 GPU；
E1 与 E4 需要 GPU，全量耗时分别为 30 分钟（3B）、2.5 小时（7B）、1.94 小时（7B 探针）。

---

# 附录（正文已移出）

正文因篇幅限制不再保留附录，全部附录内容在此存档。编号沿用原文。

## 附录 A：详细实验设置

### A.1 数据处理

MRAG-Bench 的 28 个 parquet 分片逐个校验尾部魔数，仅保留完整分片，合并后 1353 条。每条样本的查询图、检索图与标注证据图均以字节列内嵌，读取时按需解码为 RGB 图像，不落盘。检索图列表按基准给出的顺序保留，本文始终取前 5 张，不做任何重排或筛选。

Flickr30K 使用官方 test 划分的 1000 张图像，每张取五条描述中的首条，按图到文与文到图两个方向各计算一次 Recall。图像直接从缓存的压缩包流式读取。

### A.2 提示模板

答案分布读取使用同一模板：

```text
{question}
A. {option A}
B. {option B}
C. {option C}
D. {option D}
Answer with the single letter of the correct option.
```

子集视图只改变图像数量与内容，模板不变。图像按“查询图在前、证据图随后”的顺序排列，证据图保持检索顺序。

### A.3 视图构造

每条查询共构造 16 个视图：空集、全集、全集逆序、前 3、前 2、5 个留一子集、5 个单元素子集，以及 1 个无关图对照。方法本身只用其中的 12 个，即空集、全集、5 个留一子集与 5 个单元素子集。全集逆序、前 3、前 2 与无关图对照只用于基线与负结果分析，不参与方法的打分。

无关图对照取相邻样本的 5 张检索图，用其替换全部证据图，用于扣除“任意图像都会抬高置信度”这一与内容无关的效应。

### A.4 数值参数

| 参数 | 取值 | 说明 |
|---|---|---|
| 检索深度 k | 5 | 基准给定的前 5 张 |
| 视图数 | 方法 12 / 全部 16 | 2k+2 与另加 4 个对照视图 |
| 融合权重 | 0.5 / 0.5 | μ 与 γ 等权 |
| 风险水平 α | 0.05–0.45，主结果 0.35/0.40/0.45 | 低于 0.30 无可行阈值 |
| 违背概率 δ | 0.10 | 阈值选择的并界 |
| 阈值网格 G | 40 | 校准分数等距分位点 |
| 最小作答数 n_min | 15 | 低于此值的阈值不参与选择 |
| 交叉拟合折数 | 5 | 固定随机种子 0 |
| 图像像素上限 | 256×28×28 | 约 230 视觉 token/图 |
| 批大小 | 2 个视图 | 6 图/视图，显存峰值 13.2 GB |

### A.5 计算开销

单条查询 16 个视图约 7.5 s，12 个方法所需视图约 5.6 s。方法所需的 12 个视图是 16 个视图中的一部分，另外四个（全集逆序、前 3、前 2 与无关图对照）只供基线与对照使用，部署时若只跑方法本身，单条耗时与全量耗时可按视图数比例相应缩短。1353 条全量按 16 个视图计约 2.8 小时，单卡 RTX 4060 Ti 16 GB。全部基线与方法共用同一份视图输出，因此额外开销只来自阈值网格上的重扫描，量级为毫秒。

## 附录 B：额外的实验结果

### B.1 低风险水平下的空结果

α≤0.25 时所有方法在校准折上都选不出可行阈值。限制来自样本量：校准折约 1082 条，5 折时即全部数据的五分之四。这一规模与 4.1.3 节提到的早期探索不同：早期探索用不足 300 条的校准集验证机制是否可行，正式评测才改用五折协议。要认证 α=0.25 需要在大量作答样本上观测到极低的错误率，而全答案准确率本身只有 0.498，Clopper-Pearson 上界无法压到 0.25 以下。图 8 保留了这些空行，作为“样本量不足以认证低风险”的直接记录。

### B.2 校准集规模

在全量数据上重采样校准集规模从 50 到 800 的实验，每个 n 做 200 次随机划分，覆盖率随样本量单调上升：α=0.40 下从 n=50 的 0.014 升到 n=800 的 0.371，α=0.45 下从 0.030 升到 0.531。覆盖率在 200 到 800 之间仍在上升，并没有在 400 之后饱和，只是折间标准差从 0.15 左右降到 0.05。风险违反率在两种 α 下都接近 0，n≤400 的四个点上全为 0，只在 n=800 时出现，α=0.40 为 0.025、α=0.45 为 0.030。这给出一个实践下限：校准集少于 200 条时，名义保证在有限样本下会明显打折，覆盖率本身的重复性也不成立。

### B.3 阈值在各折间的波动

α=0.40 时五折选出的阈值按标准化分数计，量纲为 z 分数，分别是 0.160、0.057、0.203、0.217、0.057，对应测试折覆盖率 0.343、0.435、0.417、0.400、0.404。阈值在折间的极差是 0.160，覆盖率极差是 0.092，后者小于前者，说明折算出来的阈值虽然跳动，落在测试折上的作答比例仍然稳定。作为对照，最大概率的五折阈值是 0.098、0.027、0.289、0.687、0.183，极差 0.660，覆盖率极差 0.153，均由“分数在折间不可比”这一点看得更清楚：其阈值依赖校准折的分数分布形状，而不是一个稳定的分位点。这组数说明阈值的绝对值不宜跨折比较，覆盖率才是可比的量。

## 附录 C：并界推导

式 (19) 的证明按四步展开。

**第一步：单点有效性。** 对任意固定阈值 τ∈𝒯，令 n_τ 为校准集中分数不低于 τ 的样本数，e_τ 为其中答错的样本数。式 (17) 的 Clopper-Pearson 上界满足

$$\mathbb{P}\left(R(\tau)\le U(\tau)\right)\ge 1-\frac{\delta}{G},$$

其中 R(τ) 为该阈值在测试分布上的条件风险。这条不等式是 Clopper-Pearson 区间的定义性质，只需要校准样本与测试样本可交换，不需要任何分布假设。

**第二步：并集界。** 对 G 个候选阈值取并集，

$$\mathbb{P}\left(\exists\,\tau\in\mathcal{T}: R(\tau)>U(\tau)\right)\le\sum_{\tau\in\mathcal{T}}\mathbb{P}\left(R(\tau)>U(\tau)\right)\le G\cdot\frac{\delta}{G}=\delta.$$

**第三步：选择不引入额外失败。** 阈值的选择规则只依赖校准集，因此 $\hat{\tau}$ 是校准集的可测函数。在“所有候选阈值的上界同时有效”这个事件上，被选中的 $\hat{\tau}$ 必然满足 $R(\hat{\tau})\le U(\hat{\tau})$。

**第四步：合并。** 由上界的定义，$U(\hat{\tau})\le\alpha$ 是选择规则的前提条件。结合第三步，在第一步的事件上必有 $R(g_{\hat{\tau}})\le\alpha$。该事件的概率至少为 $1-\delta$，即式 (19)。

推导中没有用到任何关于分数分布的假设，也没有用到渐近近似。唯一的前提是校准样本与测试样本可交换，以及 Clopper-Pearson 区间在其适用范围内有效。

需要说明推导的边界：交叉拟合使同一批数据既参与校准又参与测试，折与折之间的样本不独立，“可交换”在严格意义上不成立。这一偏差的方向是低估真实条件风险：阈值选择用到了测试折的信息，因此保证了有效性被高估、实测偏离偏乐观。这一偏差在 4.4.1 节的实测中表现为 α=0.45 时有 1 个折的实测风险超过目标值，其余三个水平为 0。δ=0.10 允许的违背折数是 0.5 折，1 折仍然偏高。理论结论与实测偏差的这一差距在 5.1 节与 5.3 节如实讨论。

## 附录 D：数据与代码可用性

两个数据集均为公开数据。MRAG-Bench 发表于 ICLR 2025，arXiv:2410.08182，测试分片从 Hugging Face 数据集仓库获取。Flickr30K 从其官方发布渠道获取，使用官方 test 划分。模型权重 Qwen2.5-VL-3B-Instruct 与 CLIP 两个规模均从 Hugging Face 公开仓库加载。

实验代码、原始视图打分记录（`probe_scores.jsonl`，每行一条查询的 16 个视图答案分布）以及补充实验 E1–E6 的全部脚本与结果，见 https://github.com/data-echo-20/evidence-sufficiency-certification 。同一仓库还提供了第 5 章的完整讨论，正文因篇幅限制压缩为一段。

### 复现性清单

| 项目 | 状态 |
|------|------|
| 所有超参数是否已明确列出？ | ✓ 附录 A.4 与 `code/config.py` |
| 是否报告了多次运行的结果（均值 ± 标准差）？ | ✓ 5 折交叉拟合，报告折间标准差 |
| 是否使用了公开数据集？ | ✓ MRAG-Bench、Flickr30K |
| 数据集来源和获取方式是否已说明？ | ✓ 4.1.1 节与附录 D |
| 硬件环境（CPU/GPU 型号、显存）是否已说明？ | ✓ 4.1.2 节 |
| 软件框架和版本是否已指定？ | ✓ 4.1.2 节与 `code/requirements.txt` |
| 随机种子是否已固定？ | ✓ `config.SEED = 0` |
| 评估指标的定义和计算方式是否已明确？ | ✓ 4.1.3 节与 3.1 节式 (4) |
| 代码是否将开源并给出链接？ | ✓ https://github.com/data-echo-20/evidence-sufficiency-certification |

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

At α≤0.25 no method can select a feasible threshold on the calibration folds. A fold holds about 1,082 queries, four fifths of the data under 5 folds; certifying α=0.25 requires a very low error rate over many answered samples, whereas the full-answer accuracy is only 0.498, so the Clopper-Pearson upper bound cannot fall below 0.25. Figure 8 keeps these empty rows as a record of insufficient sample size.

### B.2 Calibration set size

Resampling the calibration size from 50 to 800 with 200 random splits per n, coverage rises monotonically: at α=0.40 from 0.014 at n=50 to 0.371 at n=800, at α=0.45 from 0.030 to 0.531, without saturating after 400, while the between-fold standard deviation falls from about 0.15 to 0.05. Violations stay at 0 for n≤400 and appear only at n=800, at 0.025 and 0.030 respectively. Below 200 calibration queries the nominal guarantee is markedly discounted.

### B.3 Fluctuation of the threshold across folds

At α=0.40 the five fold thresholds in standardized units are 0.160, 0.057, 0.203, 0.217 and 0.057, with test-fold coverages of 0.343, 0.435, 0.417, 0.400 and 0.404. The threshold range of 0.160 exceeds the coverage range of 0.092, so thresholds jump while the answered fraction stays stable. Maximum probability has ranges of 0.660 and 0.153, its threshold following the shape of the calibration distribution rather than a stable quantile. Absolute thresholds are therefore not comparable across folds; coverage is.

## Appendix C: Derivation of the union bound

The proof of Eq. (19) proceeds in four steps.

**Step 1: pointwise validity.** For any fixed τ∈𝒯 the Clopper-Pearson bound U(τ) of Eq. (17) satisfies

$$\mathbb{P}\left(R(\tau)\le U(\tau)\right)\ge 1-\frac{\delta}{G},$$

with R(τ) the conditional risk on the test distribution; this needs only exchangeability.

**Step 2: union bound.** Over the G candidate thresholds,

$$\mathbb{P}\left(\exists\,\tau\in\mathcal{T}: R(\tau)>U(\tau)\right)\le\sum_{\tau\in\mathcal{T}}\mathbb{P}\left(R(\tau)>U(\tau)\right)\le G\cdot\frac{\delta}{G}=\delta.$$

**Step 3: selection adds no further failure.** The rule reads only the calibration set, so if all upper bounds hold the selected $\hat{\tau}$ satisfies $R(\hat{\tau})\le U(\hat{\tau})$.

**Step 4: combination.** Since $U(\hat{\tau})\le\alpha$ is the precondition of the rule, on the event of Step 1, $R(g_{\hat{\tau}})\le\alpha$ with probability at least $1-\delta$, which is Eq. (19).

No score-distribution assumption or asymptotic approximation is used. Boundary: cross-fitting reuses the same data for calibration and testing and samples are not independent across folds, so the true conditional risk is underestimated and the guarantee overstated.

## Appendix D: Data and code availability

Both datasets are public. MRAG-Bench was published at ICLR 2025, arXiv:2410.08182, with test shards from the Hugging Face repository; Flickr30K comes from its official release. Qwen2.5-VL-3B-Instruct and both CLIP scales are loaded from public Hugging Face repositories. Code, the raw view scores (`probe_scores.jsonl`, one line of 16 answer distributions per query) and the scripts of all supplementary experiments E1 to E6 are available at https://github.com/data-echo-20/evidence-sufficiency-certification . The same repository holds the full discussion of Section 5, which the main text condenses for space.

### Reproducibility checklist

| Item | Status |
|------|--------|
| Are all hyperparameters explicitly listed? | ✓ Appendix A.4 and `code/config.py` |
| Are results of multiple runs reported (mean ± standard deviation)? | ✓ 5-fold cross-fitting, with between-fold standard deviations reported |
| Are public datasets used? | ✓ MRAG-Bench, Flickr30K |
| Are the dataset sources and access methods explained? | ✓ Section 4.1.1 and Appendix D |
| Is the hardware environment (CPU/GPU model, GPU memory) explained? | ✓ Section 4.1.2 |
| Are the software frameworks and versions specified? | ✓ Section 4.1.2 and `code/requirements.txt` |
| Is the random seed fixed? | ✓ `config.SEED = 0` |
| Are the definitions and computations of the evaluation metrics specified? | ✓ Section 4.1.3 and Eq. (4) in Section 3.1 |
| Will the code be released with a link? | △ The `code/` directory is currently provided with the paper; the public repository address will be added upon acceptance |

---

