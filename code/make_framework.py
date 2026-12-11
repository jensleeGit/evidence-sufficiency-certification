"""框架图与机理图：本地 HTML+CSS 生成，Playwright 渲染为 PNG。

按 skill 6.8 节的 topconf 风格：纯白底、深墨细边框、左侧窄彩色竖条、
细深灰 V 形箭头、浅灰虚线分组框。不出现实心色块、白字压色块、粗三角箭头。
"""
import os

# ---------------------------------------------------------------- 语言层
import os as _os
LANG = _os.environ.get('FIGLANG', 'zh')


def T(zh, en):
    """返回当前语言下的文本。"""
    return en if LANG == 'en' else zh

import asyncio, os, subprocess, sys

INK = '#3E4856'
TEXT = '#333B47'
MUTED = '#7A8594'
LINE = '#C9D0D8'
BLUE, TEAL, ORANGE, PURPLE, GREEN = '#5B8FCB', '#4FAE9E', '#DE9A5C', '#8B7BC0', '#6FA84F'

BASE_CSS = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: #fff; font-family: "DejaVu Serif", "Noto Serif CJK SC", "Noto Sans CJK SC", serif;
        color: {TEXT}; }}
.wrap {{ position: relative; background: #fff; padding: 26px 30px; }}
.title {{ font-size: 15px; color: {MUTED}; letter-spacing: .04em; margin-bottom: 18px; }}
.row {{ display: flex; align-items: stretch; }}
.box {{ position: relative; background: #fff; border: 1.2px solid {INK};
        border-radius: 4px; padding: 12px 14px 12px 18px; flex: 1; }}
.box::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
                border-radius: 3px 0 0 3px; background: var(--c); }}
.box h4 {{ font-size: 14.5px; font-weight: 600; color: {TEXT}; margin-bottom: 7px; }}
.box p {{ font-size: 12.5px; line-height: 1.55; color: {MUTED}; }}
.box .eq {{ font-family: "DejaVu Serif", serif; font-style: italic; font-size: 12.5px;
            color: {TEXT}; margin-top: 4px; }}
.arrow {{ width: 42px; display: flex; align-items: center; justify-content: center;
          flex: 0 0 42px; }}
.group {{ border: 1.2px dashed {LINE}; border-radius: 6px; padding: 26px 16px 16px;
          position: relative; }}
.group > .glabel {{ position: absolute; left: 14px; top: 9px; font-size: 11.5px;
                    color: {MUTED}; display: flex; align-items: center; gap: 6px; }}
.glabel i {{ width: 8px; height: 8px; border-radius: 2px; display: inline-block; }}
.badge {{ position: absolute; top: -9px; right: 10px; background: #fff; border: 1px solid {BLUE};
          color: {BLUE}; font-size: 10.5px; padding: 1px 7px; border-radius: 9px; }}
.varrow {{ height: 34px; display: flex; align-items: center; justify-content: center; }}
"""


def arrow_right(w=42, color=INK):
    return (f'<svg width="{w}" height="18" viewBox="0 0 {w} 18"><path d="M2 9 H{w-7}" '
            f'stroke="{color}" stroke-width="1.1" fill="none"/>'
            f'<path d="M{w-7} 3.5 L{w-1} 9 L{w-7} 14.5" stroke="{color}" '
            f'stroke-width="1.1" fill="none"/></svg>')


def arrow_down(h=34, color=INK):
    return (f'<svg width="18" height="{h}" viewBox="0 0 18 {h}"><path d="M9 2 V{h-7}" '
            f'stroke="{color}" stroke-width="1.1" fill="none"/>'
            f'<path d="M3.5 {h-7} L9 {h-1} L14.5 {h-7}" stroke="{color}" '
            f'stroke-width="1.1" fill="none"/></svg>')


def box(title, body, color=BLUE, eq=None, width=None, badge=None):
    st = f' style="--c:{color};' + (f'width:{width};flex:0 0 {width};' if width else '') + '"'
    e = f'<div class="eq">{eq}</div>' if eq else ''
    b = f'<span class="badge">{badge}</span>' if badge else ''
    return f'<div class="box"{st}>{b}<h4>{title}</h4><p>{body}</p>{e}</div>'


def page(body, w, h):
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}'
            f'</style></head><body><div class="wrap" style="width:{w}px;height:{h}px">'
            f'{body}</div></body></html>')


# ---------------------------------------------------------------- 图 1 总体框架
def fig_framework():
    b = [T('<div class="title">证据充分性认证的四段流水线</div>', '<div class="title">Four-stage pipeline for evidence sufficiency certification</div>')]
    b.append('<div class="row">')
    b.append(box(T('① 子集族构造', '① Subset family'),
                 T('把检索到的 k 张图按 空集 / 全集 / 留一 / 单图 四类重新组合，', 'recombine the k retrieved images into empty / full / leave-one-out / singleton,')
                 + T('得到 2k+2 个输入视图', 'yields 2k+2 input views'), BLUE, 'A(S) = {∅, I, I∖{i}, {i}}'))
    b.append(f'<div class="arrow">{arrow_right()}</div>')
    b.append(box(T('② 干预轨迹提取', '② Intervention trajectory'),
                 T('每个视图各做一次前向，记录四选项上的答案分布，形成一条', 'one forward pass per view, recording the four-option answer distribution, forming a')
                 + T('“证据被移除时结论怎么变”的轨迹', 'trajectory of “how the conclusion changes when evidence is removed”'), TEAL, 'P(y | q, S_A)'))
    b.append(f'<div class="arrow">{arrow_right()}</div>')
    b.append(box(T('③ 充分性合成', '③ Sufficiency scoring'),
                 T('轨迹归约为判别间隔与单图一致率两个标量，校准集上标准化后', 'the trajectory is reduced to two scalars, the margin and the singleton agreement rate, standardised on the calibration set and then')
                 + T('等权合并', 'equal weights'), PURPLE, 's = (μ + γ) / 2', badge=T('本文', 'Ours')))
    b.append(f'<div class="arrow">{arrow_right()}</div>')
    b.append(box(T('④ 认证决策', '④ Certified decision'),
                 T('在校准集上按条件风险上界选阈值；测试时超过阈值作答，', 'threshold chosen on the calibration set by the risk upper bound; answer if above it at test time,')
                 + T('否则弃答', 'otherwise abstain'), ORANGE, T('s ≥ τ → ŷ，否则 ⊥', 's ≥ τ → ŷ, else ⊥')))
    b.append('</div>')

    b.append(f'<div style="height:40px;display:flex;align-items:center;justify-content:center">'
             f'{arrow_down(40)}</div>')
    b.append('<div class="group">'
             f'<div class="glabel"><i style="background:{GREEN}"></i>{T('证据不足时的三种典型形态','Three typical forms of insufficient evidence')}</div>'
             '<div class="row">')
    b.append(box(T('单图独撑', 'Single-image support'), T('只有一张图能推出答案，其余四张移走后结论改变；', 'only one image implies the answer; removing others changes it;')
                             + T('一致率 α 接近 0.2，系统应保持沉默', 'agreement γ ≈ 0.2; the system should stay silent'), GREEN, width='31%'))
    b.append('<div style="width:3%"></div>')
    b.append(box(T('集体遗漏', 'Collective omission'), T('五张图都与问题相关却不含所需属性；', 'all five images are relevant yet miss the required attribute;')
                             + T('移走任意一张结论都不变，但答案本身错', 'removing any image leaves the answer unchanged, but the answer is wrong'), GREEN, width='31%'))
    b.append('<div style="width:3%"></div>')
    b.append(box(T('被干扰带偏', 'Distractor pull'), T('无关图把答案推向另一选项；', 'irrelevant images push the answer to another option;')
                               + T('答案分布偏移很大，方向却是错的', 'the distribution shifts a lot, but in the wrong direction'), GREEN, width='31%'))
    b.append('</div></div>')
    return page(''.join(b), int(1240 * (1.18 if LANG == 'en' else 1.0)), 585)


# ---------------------------------------------------------------- 图 2 子集族机理
def fig_mech_subset():
    def cell(txt, c=BLUE, sub=''):
        return (f'<div style="border:1.1px solid {INK};border-left:4px solid {c};'
                f'border-radius:4px;padding:8px 10px;font-size:12.5px;color:{TEXT};'
                f'background:#fff">{txt}<div style="font-size:11px;color:{MUTED};'
                f'margin-top:3px">{sub}</div></div>')
    b = [T('<div class="title">子集族的构造：从 k 个下标到 2k+2 次前向</div>', '<div class="title">Subset family: from k indices to 2k+2 forward passes</div>')]
    b.append('<div class="row" style="gap:22px;align-items:flex-start">')
    # 左：下标集
    b.append('<div style="flex:0 0 210px">')
    b.append(f'<div style="font-size:12.5px;color:{MUTED};margin-bottom:8px">{T('检索证据的下标集','Index set of retrieved evidence')}</div>')
    b.append(f'<div style="display:flex;gap:6px">')
    for i in range(5):
        b.append(f'<div style="width:34px;height:34px;border:1.1px solid {INK};'
                 f'border-left:4px solid {BLUE};border-radius:4px;display:flex;'
                 f'align-items:center;justify-content:center;font-size:13px">{i+1}</div>')
    b.append('</div>')
    b.append(f'<div style="font-size:12px;color:{MUTED};margin-top:14px;line-height:1.6">'
             + T('k = 5 时，全子集枚举需 2<sup>5</sup> = 32 次前向；<br>'
                 'k = 20 时升至 10<sup>6</sup> 量级，不可行。<br>'
                 '因此只保留一阶与二阶视图。</div>',
                 'At k = 5, full enumeration needs 2<sup>5</sup> = 32 forward passes;<br>'
                 'at k = 20 it reaches 10<sup>6</sup>, which is infeasible.<br>'
                 'We therefore keep only first- and second-order views.</div>'))

    b.append('</div>')
    b.append(f'<div class="arrow">{arrow_right(36)}</div>')
    # 右：四类视图
    b.append('<div style="flex:1">')
    b.append('<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">')
    b.append(cell(T('空集 ∅', 'Empty set ∅'), BLUE, T('参数化先验 P(y|q,∅)，一切干预的参照点', 'parametric prior P(y|q,∅), reference for all interventions')))
    b.append(cell(T('全集 I', 'Full set I'), TEAL, T('系统实际看到的分布，决定点预测 ŷ', 'the distribution the system actually sees; fixes the point prediction ŷ')))
    b.append(cell(T('留一 I∖{i}，共 k 个', 'Leave-one-out I∖{i}, k of them'), PURPLE, T('去掉一张后结论是否站得住 → 判别间隔 μ', 'does removing one still hold → margin μ')))
    b.append(cell(T('单图 {i}，共 k 个', 'Singletons {i}, k of them'), ORANGE, T('单独一张能否推出同一答案 → 一致率 γ', 'does one image suffice → agreement γ')))
    b.append('</div>')
    b.append(f'<div style="font-size:12px;color:{MUTED};margin-top:12px;line-height:1.6">'
             + T('四类视图合计 2k+2 个。每个视图单独做一次前向，'
                 '彼此之间不共享计算图，这是后续统计量可被逐项解释的前提。</div>',
                 'The four families total 2k+2 views. Each view gets its own forward pass and'
                 ' they share no computation graph, which is what makes the statistic'
                 ' interpretable term by term.</div>'))

    b.append('</div></div>')
    return page(''.join(b), int(1180 * (1.18 if LANG == 'en' else 1.0)), 372)


# ---------------------------------------------------------------- 图 3 打分机理
def fig_mech_score():
    b = [T('<div class="title">充分性统计量的算子级构成</div>', '<div class="title">Operator-level construction of the sufficiency statistic</div>')]
    b.append('<div class="row" style="gap:0;align-items:center">')
    b.append(box(T('答案分布集', 'Answer distribution set'),
                 T('全集与 k 个留一视图的<br>四选项概率', 'four-option probabilities of the full set<br>and the k leave-one-out views'), BLUE, width='150px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('逐视图间隔', 'Per-view margin'),
                 T('μ<sub>i</sub> = P(ŷ) − P(次优)<br>排序是否翻转一目了然', 'μ<sub>i</sub> = P(ŷ) − P(runner-up)<br>shows whether the ranking flips'), TEAL, width='182px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('均值归约', 'Mean reduction'),
                 T('μ = (1/k)Σ μ<sub>i</sub><br>k 次前向，非 2<sup>k</sup>', 'μ = (1/k)Σ μ<sub>i</sub><br>k forwards, not 2<sup>k</sup>'), PURPLE, width='150px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('标准化', 'Standardise'),
                 T('校准集均值方差<br>测试样本不参与', 'calibration mean and SD<br>test samples do not participate'), ORANGE, width='150px'))
    b.append('</div>')

    b.append(f'<div class="varrow">{arrow_down(26)}</div>')
    b.append('<div class="row" style="gap:0;align-items:center">')
    b.append(box(T('单图视图集', 'Singleton view set'),
                 T('k 个单图视图的<br>argmax 结果', 'argmax of the k<br>singleton views'), BLUE, width='150px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('一致计数', 'Agreement count'),
                 T('γ = (1/k)Σ 1[argmax = ŷ]<br>多图是否各自独立支撑', 'γ = (1/k)Σ 1[argmax = ŷ]<br>do several images independently agree'), TEAL, width='182px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('二值均值', 'Binary mean'),
                 T('取值 {0, 1/k, …, 1}', 'takes values {0, 1/k, …, 1}'), PURPLE, width='150px'))
    b.append(f'<div class="arrow">{arrow_right(34)}</div>')
    b.append(box(T('标准化', 'Standardise'),
                 T('同一校准集统计量', 'Same calibration-set statistics'), ORANGE, width='150px'))
    b.append('</div>')

    b.append(f'<div class="varrow">{arrow_down(26)}</div>')
    b.append('<div class="row">')
    b.append(box(T('等权合成与压缩', 'Equal-weight composition and squashing'),
                 T('两项各管一个不可替代的方面：间隔管“领先够不够”，一致率管“是不是多图共同支撑”。', 'Each captures an irreplaceable aspect: the margin asks “is the lead sufficient”, agreement asks “do several images support it jointly”.')
                 + T('等权避免引入额外自由度，使有限样本保证的推导不必计入权重估计的不确定性。', 'Equal weights avoid extra degrees of freedom, so the finite-sample guarantee need not account for weight-estimation uncertainty.'),
                 PURPLE, T('s = (μ + γ) / 2，　s̃ = σ(s) ∈ (0,1)', 's = (μ + γ) / 2,  s̃ = σ(s) ∈ (0,1)'), badge=T('本文', 'Ours')))
    b.append('</div>')
    return page(''.join(b), int(1000 * (1.18 if LANG == 'en' else 1.0)), 372)


# ---------------------------------------------------------------- 图 4 共形校准机理
def fig_mech_conformal():
    def step(txt, c, sub=''):
        return (f'<div style="border:1.1px solid {INK};border-left:4px solid {c};'
                f'border-radius:4px;padding:7px 12px;margin-bottom:7px">'
                f'<span style="font-size:12.5px">{txt}</span>'
                + (f'<span style="font-size:11px;color:{MUTED};margin-left:8px">{sub}</span>'
                   if sub else '') + '</div>')
    b = [T('<div class="title">阈值选择：从候选中挑出最左的可行点</div>', '<div class="title">Threshold selection: the leftmost feasible point</div>')]
    b.append('<div class="row" style="gap:20px;align-items:stretch">')
    b.append('<div class="group" style="flex:1">'
             f'<div class="glabel"><i style="background:{BLUE}"></i>校准集 · 离线执行一次</div>')
    b.append(step(T('① 候选网格：40 个等距分位点', '① Candidate grid: 40 equally spaced quantiles'), BLUE))
    b.append(step(T('② 对每个 τ，取作答集 A(τ) = {s ≥ τ}', '② For each τ, answered set A(τ) = {s ≥ τ}'), TEAL))
    b.append(step(T('③ 计算条件风险上界 U(τ)', '③ Conditional-risk upper bound U(τ)'), PURPLE, 'Clopper–Pearson'))
    b.append(step(T('④ 取最左满足 U ≤ α 且 n<sub>τ</sub> ≥ 15 的 τ', '④ Leftmost τ with U ≤ α and n<sub>τ</sub> ≥ 15'), ORANGE))
    b.append(f'<div style="font-size:11.5px;color:{MUTED};margin-top:6px;line-height:1.6">'
             f'阈值越小作答集越大，而可行性随阈值增大单调放松，故最左可行点覆盖率最高。</div>')
    b.append('</div>')
    b.append('<div class="group" style="flex:1">'
             f'<div class="glabel"><i style="background:{ORANGE}"></i>测试时 · 逐条在线执行</div>')
    b.append(step(T(T('① 单条查询做 2k+2 次前向', '① 2k+2 forward passes per query'), '① 2k+2 forward passes per query'), BLUE))
    b.append(step(T('② 合成充分性分数 s̃', '② Composite sufficiency score s̃'), PURPLE))
    b.append(step(T('③ 与固定阈值 τ̂ 比较', '③ Compare with the fixed threshold τ̂'), TEAL))
    b.append(step(T('④ 输出答案 ŷ，或弃答 ⊥', '④ Output ŷ, or abstain ⊥'), GREEN))
    b.append(f'<div style="font-size:11.5px;color:{MUTED};margin-top:6px;line-height:1.6">'
             f'阈值一次选定后固定，测试阶段不做任何统计判断——保证的可检验性正来自这一点。</div>')
    b.append('</div></div>')
    b.append(f'<div style="margin-top:14px;font-size:11.5px;color:{MUTED};line-height:1.6;'
             f'border-top:1px dashed {LINE};padding-top:10px">'
             f'风险保证：对任意固定 τ，上界以 1−δ/G 成立；对 G 个候选做并集界，'
             f'总违背概率不超过 δ；τ̂ 必在候选集内，故 P(R ≤ α) ≥ 1−δ。</div>')
    return page(''.join(b), int(1040 * (1.18 if LANG == 'en' else 1.0)), 430)


FIGS = [('fig01_framework', fig_framework, 1240, 585),
        ('fig02_mech_subset', fig_mech_subset, 1180, 372),
        ('fig03_mech_score', fig_mech_score, 1000, 372),
        ('fig04_mech_conformal', fig_mech_conformal, 1040, 430)]


async def main():
    from playwright.async_api import async_playwright
    base = os.environ.get('MRAG_FIG', 'figures')
    async with async_playwright() as pw:
        br = await pw.chromium.launch(args=['--no-sandbox', '--font-render-hinting=none'])
        for name, fn, w, h in FIGS:
            html_path = os.path.join(base, 'src', name + '.html')
            png_path = os.path.join(base, name + '.png')
            open(html_path, 'w').write(fn())
            w2 = int(w * (1.18 if LANG == 'en' else 1.0))
            pg = await br.new_page(viewport={'width': w2, 'height': h},
                                   device_scale_factor=3)
            await pg.goto('file://' + html_path)
            await pg.wait_for_timeout(400)
            h2 = await pg.evaluate("() => document.body.scrollHeight")
            await pg.set_viewport_size({'width': w2, 'height': max(int(h2), h)})
            await pg.wait_for_timeout(200)
            await pg.screenshot(path=png_path,
                                clip={'x': 0, 'y': 0, 'width': w2, 'height': max(int(h2), h)})
            await pg.close()
            print('saved', png_path, os.path.getsize(png_path))
        await br.close()


if __name__ == '__main__':
    asyncio.run(main())
