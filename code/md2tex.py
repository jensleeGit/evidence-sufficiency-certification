"""paper.md → LaTeX（ctexart，双栏）→ PDF，用于核实实际页数。

本机没有 pandoc，所以自带一个针对本文档 Markdown 子集的转换器。
支持：标题、段落、行间公式（含 \\tag）、行内公式、加粗、行内代码、
图片、管道表格、无序列表、分隔线、参考文献条目。

用法：
    python md2tex.py paper.md paper.tex
    xelatex -interaction=nonstopmode paper.tex
"""
import re
import sys

PREAMBLE = r"""\documentclass[10pt,twocolumn,a4paper]{ctexart}
\usepackage[margin=1.9cm,columnsep=0.62cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{caption}
\usepackage{titlesec}
\usepackage[hidelinks]{hyperref}
\setCJKmainfont{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans Mono CJK SC}
\setmainfont{DejaVu Serif}
\captionsetup{font=small,labelsep=quad}
\titleformat{\section}{\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.5em}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{\thesubsubsection}{0.5em}{}
\setlength{\parskip}{2pt}
\setlength{\parindent}{0pt}
\linespread{1.10}
\setcounter{topnumber}{3}
\setcounter{totalnumber}{4}
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.6}
\renewcommand{\textfraction}{0.12}

\renewcommand{\figurename}{图}
\renewcommand{\tablename}{表}
\renewcommand{\refname}{参考文献}
\begin{document}
"""


AUTHOR_BLOCK = r"""\begin{center}{\normalsize 李智超\textsuperscript{1}\quad 李振\textsuperscript{2,*}}\\[3pt]
{\small \textsuperscript{1}山东大学（威海）信息化工作办公室，山东威海 264209}\\
{\small \textsuperscript{2}山东大学数智化支撑研究院，山东济南 250100}\\[2pt]
{\small \textsuperscript{*}通信作者：李振，\texttt{lizhen@sdu.edu.cn}}\end{center}
\vspace{8pt}
"""

ESC_MAP = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_',
           '{': r'\{', '}': r'\}', '\\': r'\textbackslash{}',
           '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}


def figwidth(path):
    """按图像长宽比决定缩放：高瘦图缩小更多，横图接近满栏。"""
    try:
        from PIL import Image
        w, h = Image.open(path).size
    except Exception:
        return '1.0'
    a = h / float(w)
    if a > 0.92:
        return '0.66'
    if a > 0.75:
        return '0.75'
    if a > 0.55:
        return '0.85'
    return '0.90'


def esc(s: str) -> str:
    """逐字符转义正文中的 LaTeX 特殊字符（数学段已单独处理）。"""
    return ''.join(ESC_MAP.get(ch, ch) for ch in s)


def inline(s: str) -> str:
    """处理行内标记：按 $...$ 切分，数学段原样保留，其余段做转义与加粗。"""
    s = s.replace('`', '\x00')
    out = []
    for p in re.split(r'(\$[^$]*\$)', s):
        if len(p) > 1 and p.startswith('$') and p.endswith('$'):
            out.append(p)
            continue
        # 行内代码：\x00...\x00 之间原样进 \texttt
        pieces = p.split('\x00')
        buf = []
        for k, piece in enumerate(pieces):
            if k % 2 == 1:                    # 代码段
                buf.append(r'\texttt{' + piece.replace('_', r'\_') + '}')
            else:
                t = esc(piece)
                t = t.replace('\\_', '\\_')
                t = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', t)
                buf.append(t)
        if len(pieces) % 2 == 0:              # 未闭合的代码标记，补上闭合
            buf.append('}')
        out.append(''.join(buf))
    return ''.join(out)


def conv_table(block, num=None):
    rows = [r for r in block if r.strip().startswith('|')]
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    cells = [c for c in cells if not all(set(x) <= set('-: ') for x in c)]
    ncol = max(len(c) for c in cells)
    spec = ('p{' + format(0.9 / ncol, '.3f') + r'\linewidth}') * ncol
    out = [r'\begin{center}\small']
    if num is not None:
        out.append('\\textbf{表 ' + str(num) + '}\\par\\vspace{2pt}')
    out += [r'\begin{tabular}{' + spec + '}', r'\toprule']
    for i, c in enumerate(cells):
        c = c + [''] * (ncol - len(c))
        out.append(' & '.join(inline(x) for x in c) + r' \\')
        out.append(r'\midrule' if i == 0 else r'\midrule')
    out[-1] = r'\bottomrule'
    out += [r'\end{tabular}', r'\end{center}']
    return out


def convert(md_text: str) -> str:
    lines = md_text.split('\n')
    out = []
    refs_open = False
    figno = 0
    tabno = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s:
            out.append('')
            i += 1
            continue

        # 标题
        m = re.match(r'^(#{1,4})\s+(.*)$', s)
        if m:
            lvl, txt = len(m.group(1)), inline(m.group(2))
            if lvl == 1:
                out.append(r'\begin{center}{\LARGE\bfseries ' + txt + r'}\end{center}')
                out.append(r'\vspace{4pt}')
                out.append(AUTHOR_BLOCK)
            elif lvl == 2:
                if refs_open and not txt.startswith('附录'):
                    out.append(r'}')
                    refs_open = False
                out.append(r'\section*{' + txt + '}')
            elif lvl == 3:
                out.append(r'\subsection*{' + txt + '}')
            else:
                out.append(r'\subsubsection*{' + txt + '}')
            i += 1
            continue

        # 代码块 ```lang ... ```
        if s.startswith('```'):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append(r'\begin{center}\begin{minipage}{0.9\linewidth}')
            out.append(r'\footnotesize\begin{verbatim}')
            out.extend(buf)
            out.append(r'\end{verbatim}\end{minipage}\end{center}')
            continue

        # 分隔线
        if s == '---':
            out.append(r'\par\noindent\rule{\linewidth}{0.4pt}\par')
            i += 1
            continue

        # 行间公式（单行）
        if s.startswith('$$') and s.endswith('$$') and len(s) > 4:
            body = s[2:-2].strip()
            body = re.sub(r'\\tag\{(\d+)\}',
                          lambda m: r'\tag{' + m.group(1) + '}', body)
            out.append(r'\begin{equation*}')
            out.append(body)
            out.append(r'\end{equation*}')
            i += 1
            continue

        # 图片
        m = re.match(r'^!\[(.*?)\]\((.*?)\)$', s)
        if m:
            alt, path = m.group(1), m.group(2)
            out.append(r'\begin{figure}[htbp]')
            out.append(r'\centering')
            wid = figwidth(path)
            out.append(r'\includegraphics[width=' + wid + r'\linewidth]{' + path + '}')
            cap = re.sub(r'^图\s*\d+\s*', '', alt)
            out.append(r'\caption*{图 ' + str(figno + 1) + r'　' + inline(cap) + '}')
            figno += 1
            out.append(r'\end{figure}')
            i += 1
            continue

        # 表格
        if s.startswith('|'):
            block = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                block.append(lines[i])
                i += 1
            # 表格标题行（表 1　...）
            out.extend(conv_table(block, tabno + 1))
            tabno += 1
            continue

        # 无序列表
        if s.startswith('- '):
            out.append(r'\begin{itemize}\setlength{\itemsep}{0pt}')
            while i < len(lines) and lines[i].strip().startswith('- '):
                out.append(r'\item ' + inline(lines[i].strip()[2:]))
                i += 1
            out.append(r'\end{itemize}')
            continue

        # 参考文献条目：每条一段，不缩进
        if re.match(r'^\[\d+\]', s):
            if not refs_open:
                out.append(r'{\footnotesize')
                refs_open = True
            out.append(r'\noindent\hangindent=1.2em ' + inline(s) + r'\par')
            i += 1
            continue

        # 普通段落
        out.append(inline(s) + '\n')
        i += 1

    if refs_open:
        out.append(r'}')
    return PREAMBLE + '\n'.join(out) + '\n\\end{document}\n'


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    tex = convert(open(src).read())
    # 图片路径相对论文根目录，编译目录也放在根目录，无需改写
    open(dst, 'w').write(tex)
    print('written', dst, len(tex))
