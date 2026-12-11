"""本地 HTML+CSS 框架图渲染（skill 6.8 节路线的 Linux 实现）。

用 Playwright 的 Chromium 无头浏览器把 HTML 渲染成高分辨率 PNG。
相比 skill 原文里 Chrome 的 --screenshot 命令行方式，这里用 Playwright
可以精确控制 viewport 与 deviceScaleFactor，且不依赖 /usr/bin 下是否装了 Chrome。

用法：
    python render_html.py fig1.html fig1.png --width 1600 --height 900 --scale 2
"""
import argparse, asyncio, os, sys
from playwright.async_api import async_playwright


async def render(html, png, w, h, scale):
    html = os.path.abspath(html)
    png = os.path.abspath(png)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=['--no-sandbox', '--font-render-hinting=none'])
        page = await browser.new_page(
            viewport={'width': w, 'height': h}, device_scale_factor=scale)
        await page.goto('file://' + html)
        await page.wait_for_timeout(400)          # 等字体与布局稳定
        await page.screenshot(path=png, clip={'x': 0, 'y': 0, 'width': w, 'height': h})
        await browser.close()
    print('saved', png, os.path.getsize(png))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('html')
    ap.add_argument('png')
    ap.add_argument('--width', type=int, default=1600)
    ap.add_argument('--height', type=int, default=900)
    ap.add_argument('--scale', type=int, default=2)
    a = ap.parse_args()
    asyncio.run(render(a.html, a.png, a.width, a.height, a.scale))


if __name__ == '__main__':
    main()
