"""把 chapters/*.md 与 appendix/appendix.md 拼成 paper.md（或 paper_vN.md）。

各章文件用一级标题 `# N 标题`，拼装时整体下降一级，变成总文档的二级标题。
用法：python assemble.py paper.md
"""
import re, sys

def shift(text, n=1):
    out = []
    for line in text.split('\n'):
        m = re.match(r'^(#{1,6})(\s)', line)
        if m:
            lvl = len(m.group(1))
            out.append('#' * (lvl + n) + line[lvl:])
        else:
            out.append(line)
    return '\n'.join(out)

CHAPTERS = ['chapters/02-introduction.md', 'chapters/03-related-work.md',
            'chapters/04-method.md', 'chapters/05-experiment.md',
            'chapters/06-conclusion.md']

def main(out):
    parts = ['# 证据充分性认证：面向多模态检索增强生成的选择性回答\n']
    ab = open('chapters/01-abstract.md').read().replace('# 摘要', '## 摘要', 1)
    parts.append(ab.strip() + '\n')
    for f in CHAPTERS:
        parts.append(shift(open(f).read().strip()) + '\n')
    refs = [l for l in open('chapters/07-references.md').read().split('\n')
            if not l.startswith('> GB/T')]
    parts.append(shift('\n'.join(refs).strip()) + '\n')
    parts.append('---\n\n' + shift(open('appendix/appendix.md').read().strip()) + '\n')
    open(out, 'w').write('\n'.join(parts))
    print('written', out)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'paper.md')
