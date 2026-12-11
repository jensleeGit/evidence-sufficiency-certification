"""MRAG-Bench 集合级证据干预打分。

对每条查询计算 11 个证据子集下的答案分布：
  empty(0), full(5), 5 个留一集, 5 个单元素集
输出 JSONL，供后续共形风险控制与基线对比使用。
"""
import os
import argparse, glob, io, json, os, time
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MID = 'Qwen/Qwen2.5-VL-3B-Instruct'
FULL = [0, 1, 2, 3, 4]


def load_rows():
    files = sorted(glob.glob(os.environ.get('MRAG_DATA_ROOT', 'datasets/mrag') + '/test-*-of-000028.parquet'))
    good = []
    for f in files:
        with open(f, 'rb') as fh:
            fh.seek(-4, 2)
            if fh.read(4) == b'PAR1':
                good.append(f)
    df = pd.concat([pd.read_parquet(f) for f in good], ignore_index=True)
    return df


def subsets():
    out = [('empty', []), ('full', FULL), ('full_rev', FULL[::-1]),
           ('top3', [0, 1, 2]), ('top2', [0, 1])]
    for i in FULL:
        out.append((f'loso{i}', [j for j in FULL if j != i]))
    for i in FULL:
        out.append((f'single{i}', [i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=os.environ.get('MRAG_RAW_SCORES', 'database/raw/probe_scores.jsonl'))
    args = ap.parse_args()

    df = load_rows()
    if args.limit:
        df = df.iloc[:args.limit]
    print('rows', len(df), flush=True)

    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MID, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    # 限制每张图的最长边像素，避免 6 图同批时激活值撑爆 16 GB 显存
    p = AutoProcessor.from_pretrained(MID, max_pixels=256 * 28 * 28)
    letter_ids = [p.tokenizer.encode(c, add_special_tokens=False)[0] for c in 'ABCD']

    def to_img(d):
        return Image.open(io.BytesIO(d['bytes'])).convert('RGB')

    def build_text(r):
        return (f"{r['question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n"
                "Answer with the single letter of the correct option.")

    subs = subsets()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    n_done = 0

    with open(args.out, 'w') as fo:
        for idx in range(len(df)):
            r = df.iloc[idx]
            qimg = to_img(r['image'])
            ev = [to_img(x) for x in r['retrieved_images']]
            gt = [to_img(x) for x in r['gt_images']]
            txt = build_text(r)

            texts, imgs = [], []
            for _, sel in subs:
                texts.append(p.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}] * (1 + len(sel))
                      + [{"type": "text", "text": txt}]}],
                    tokenize=False, add_generation_prompt=True))
                imgs.append([qimg] + [ev[j] for j in sel])

            # 无关图对照：换成相邻样本的 5 张检索图，检验得分是否只对「图的数量」敏感
            other = df.iloc[(idx + 1) % len(df)]
            rand_imgs = [to_img(x) for x in other['retrieved_images']][:5]
            texts.append(p.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}] * 6
                  + [{"type": "text", "text": txt}]}],
                tokenize=False, add_generation_prompt=True))
            imgs.append([qimg] + rand_imgs)
            subs_all = subs + [('rand5', FULL)]

            probs = {}
            for s in range(0, len(texts), 2):
                tb = texts[s:s + 2]
                ib = [im for grp in imgs[s:s + 2] for im in grp]
                inp = p(text=tb, images=ib, return_tensors='pt', padding=True).to('cuda')
                with torch.inference_mode():
                    lg = m(**inp).logits[:, -1, :]
                pr = torch.softmax(lg[:, letter_ids].float(), -1).cpu().tolist()
                for k, pv in enumerate(pr):
                    probs[subs_all[s + k][0]] = pv
                del inp, lg
            torch.cuda.empty_cache()

            rec = {
                'idx': int(idx), 'id': int(r['id']),
                'aspect': r['aspect'], 'scenario': r['scenario'],
                'image_type': r['image_type'], 'source': r['source'],
                'question': r['question'],
                'options': [r['A'], r['B'], r['C'], r['D']],
                'answer_choice': r['answer_choice'],
                'answer_index': 'ABCD'.index(r['answer_choice']),
                'n_retrieved': len(ev), 'n_gt': len(gt),
                'probs': probs,
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fo.flush()
            n_done += 1
            if n_done % 20 == 0:
                el = time.time() - t0
                print(f'{n_done}/{len(df)} {el:.0f}s eta {el / n_done * (len(df) - n_done):.0f}s',
                      flush=True)
    print('done', n_done, round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
