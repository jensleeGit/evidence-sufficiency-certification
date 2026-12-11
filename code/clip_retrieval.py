"""Flickr30K 双向检索基线：CLIP ViT-B/32 与 ViT-L/14。

图像特征与文本特征各自 L2 归一化后点积，按 1000 图子集计算 R@1/5/10 与中位排名。
图像从 HF 缓存里的 flickr30k-images.zip 直接流式读取，不解压到磁盘。
"""
import os
import glob, json, os, sys, time, zipfile, io
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

OUT = os.environ.get('MRAG_RES', 'database/results')
os.makedirs(OUT, exist_ok=True)
N = 1000
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def find_files():
    base = os.environ.get('FLICKR30K_CACHE', '~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots')
    snap = sorted(glob.glob(base + '/*/'))[-1]
    ann = os.path.join(snap, 'flickr_annotations_30k.csv')
    zpath = os.path.join(snap, 'flickr30k-images.zip')
    return ann, zpath


def main():
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=N)
    ap.add_argument('--device', default=DEV)
    ap.add_argument('--models', default='base32,large14')
    a = ap.parse_args()
    dev = a.device
    n_img = a.n
    ann, zpath = find_files()
    df = pd.read_csv(ann)
    print('annotations', df.shape, df.columns.tolist())
    # 官方 test 划分 1000 图；每图取第一条 caption
    if 'split' in df.columns:
        df = df[df['split'] == 'test']
    df = df.drop_duplicates('filename').head(n_img).reset_index(drop=True)
    print('using', len(df), 'images')

    zf = zipfile.ZipFile(zpath)
    names = [n for n in zf.namelist() if n.lower().endswith('.jpg')]
    by_stem = {os.path.splitext(os.path.basename(n))[0]: n for n in names}

    imgs = []
    for fn in df['filename']:
        stem = os.path.splitext(os.path.basename(str(fn)))[0]
        key = stem if stem in by_stem else str(fn)
        if key not in by_stem:
            raise KeyError(f'{fn} not found in zip ({len(by_stem)} entries)')
        imgs.append(Image.open(io.BytesIO(zf.read(by_stem[key]))).convert('RGB'))
    print('loaded', len(imgs), 'images')

    # raw 列是每条图 5 条 caption 的 JSON 数组，取第一条作为检索文本
    import json as _json

    def first_cap(v):
        try:
            arr = _json.loads(v) if isinstance(v, str) else v
            return str(arr[0]).strip()
        except Exception:
            return str(v)

    texts = [first_cap(x) for x in df['raw']] if 'raw' in df.columns else \
        [str(x) for x in df[df.columns[1]]]
    print('sample caption:', texts[0][:80])

    res = {}
    cand = [('openai/clip-vit-base-patch32', 'ViT-B/32'),
            ('openai/clip-vit-large-patch14', 'ViT-L/14')]
    want = [x.strip() for x in a.models.split(',')]
    sel = [c for c in cand if (c[1] == 'ViT-B/32' and 'base32' in want)
           or (c[1] == 'ViT-L/14' and 'large14' in want)]
    for mid, tag in sel:
        t0 = time.time()
        model = CLIPModel.from_pretrained(mid, torch_dtype=torch.float32).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(mid)

        B = 16 if dev == 'cpu' else 64
        with torch.inference_mode():
            feats = []
            for i in range(0, len(imgs), B):
                ib = proc(images=imgs[i:i + B], return_tensors='pt', padding=True)
                v = model.get_image_features(**{k: t.to(dev) for k, t in ib.items()})
                feats.append((v.pooler_output if hasattr(v, 'pooler_output') else v).float().cpu())
            iv = torch.cat(feats)
            feats = []
            for i in range(0, len(texts), B):
                tb = proc(text=texts[i:i + B], return_tensors='pt', padding=True,
                          truncation=True)
                v = model.get_text_features(**{k: t.to(dev) for k, t in tb.items()})
                feats.append((v.pooler_output if hasattr(v, 'pooler_output') else v).float().cpu())
            tv = torch.cat(feats)
        iv = F.normalize(iv, dim=-1)
        tv = F.normalize(tv, dim=-1)
        sim = (iv @ tv.T).numpy()                # i2t: 行是图，列是文

        def rank_stats(S):
            """S[i,j]=第 i 个查询对第 j 个目标的相似度，正例在对角线。"""
            order = np.argsort(-S, axis=1)
            ranks = np.array([np.where(order[i] == i)[0][0] + 1 for i in range(len(S))])
            return {f'R@{k}': float((ranks <= k).mean()) for k in (1, 5, 10)} | {
                'median_rank': float(np.median(ranks)), 'n': int(len(S))}

        r = {'model': tag, 'dataset': 'Flickr30K', 'subset': len(df),
             'i2t': rank_stats(sim), 't2i': rank_stats(sim.T),
             'seconds': round(time.time() - t0, 1)}
        res[tag] = r
        print(tag, json.dumps(r, ensure_ascii=False))

        del model
        torch.cuda.empty_cache()

    with open(os.path.join(OUT, 'clip_flickr30k.json'), 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('saved')


if __name__ == '__main__':
    main()
