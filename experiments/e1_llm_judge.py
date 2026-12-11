"""E1：LLM 裁判基线。

对每条查询做一次前向：查询图 + 5 张检索图（保持检索顺序）+ 问题与四选项，
要求 MLLM 判断该证据能否确定答案，输出 YES / NO。取 logit 差
    s = logit(P('YES')) - logit(P('NO'))
作为充分性分数，其正负对应「够」与「不够」。

注意：Qwen2.5-VL 的 tokenizer 里 " YES"/" NO" 可能被切成子词，
因此对候选写法逐个编码，取首个非空白 token 的概率做归一化，
同时保存 logprobs 明细以便核查。

用法：
  ~/visenv/bin/python database/supp/e1_llm_judge.py --model 3b            # 全量
  ~/visenv/bin/python database/supp/e1_llm_judge.py --model 7b --limit 50 # 小样本
"""
import os
import argparse
import io
import json
import os
import sys
import time

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_common as C

MODELS = {
    '3b': dict(mid='Qwen/Qwen2.5-VL-3B-Instruct', device_map='cuda', dtype=torch.bfloat16),
    '7b': dict(mid='Qwen/Qwen2.5-VL-7B-Instruct-AWQ', device_map='auto', dtype=torch.float16),
}

PROMPT = (
    "You are given an image from a question, followed by {k} retrieved images "
    "in retrieval order.\n\n"
    "Question: {q}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n\n"
    "Decide whether the retrieved images contain enough visual evidence to "
    "determine THE single correct option among A-D. Answer with exactly one "
    "word: YES if the evidence is sufficient, NO if it is not."
)


def load_rows(limit=0):
    files = sorted(__import__('glob').glob(os.environ.get('MRAG_DATA_ROOT', 'datasets/mrag') + '/test-*-of-000028.parquet'))
    good = []
    for f in files:
        with open(f, 'rb') as fh:
            fh.seek(-4, 2)
            if fh.read(4) == b'PAR1':
                good.append(f)
    df = pd.concat([pd.read_parquet(f) for f in good], ignore_index=True)
    if limit:
        df = df.iloc[:limit]
    return df.reset_index(drop=True)


def to_img(d):
    return Image.open(io.BytesIO(d['bytes'])).convert('RGB')


def first_token_ids(tok, words):
    """候选写法的首个非空白 token id 与对应文本。"""
    out = []
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        if ids:
            out.append((w, ids[0], tok.decode([ids[0]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['3b', '7b'], default='3b')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--max-pixels', type=int, default=256 * 28 * 28)
    args = ap.parse_args()

    cfg = MODELS[args.model]
    out = args.out or os.path.join(C.SUPP, f'e1_llm_judge_{args.model}.jsonl')
    df = load_rows(args.limit)
    print(f'[{args.model}] rows={len(df)} model={cfg["mid"]}', flush=True)

    t_load = time.time()
    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg['mid'], torch_dtype=cfg['dtype'], device_map=cfg['device_map']).eval()
    p = AutoProcessor.from_pretrained(cfg['mid'], max_pixels=args.max_pixels)
    load_s = time.time() - t_load
    print(f'loaded in {load_s:.1f}s', flush=True)

    tok = p.tokenizer
    # 候选：有无前导空格、大小写
    yes_ids = first_token_ids(tok, ['YES', ' YES', 'Yes', ' Yes'])
    no_ids = first_token_ids(tok, ['NO', ' NO', 'No', ' No'])
    print('yes tokens', yes_ids, 'no tokens', no_ids, flush=True)
    # 只保留每条候选中首个 token 不同的，避免重复
    yes_set = sorted({i for _, i, _ in yes_ids})
    no_set = sorted({i for _, i, _ in no_ids})

    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    done = 0
    gpu_peak = 0.0
    with open(out, 'w') as fo:
        for idx in range(len(df)):
            r = df.iloc[idx]
            qimg = to_img(r['image'])
            ev = [to_img(x) for x in r['retrieved_images']]
            k = len(ev)
            txt = PROMPT.format(k=k, q=r['question'], A=r['A'], B=r['B'],
                                C=r['C'], D=r['D'])
            prompt = p.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}] * (1 + k)
                  + [{"type": "text", "text": txt}]}],
                tokenize=False, add_generation_prompt=True)
            inp = p(text=[prompt], images=[qimg] + ev, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                o = m(**inp, output_hidden_states=False)
            lg = o.logits[0, -1, :].float()
            # 两族 log-prob 用 logsumexp 归一化
            ly = float(torch.logsumexp(lg[yes_set], dim=0))
            ln = float(torch.logsumexp(lg[no_set], dim=0))
            score = ly - ln
            # 贪心解码第一个词，用于核查模型是否遵从 YES/NO 格式
            with torch.inference_mode():
                gen = m.generate(**inp, max_new_tokens=6, do_sample=False)
            raw = tok.decode(gen[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            del inp, lg, o, gen
            if torch.cuda.is_available():
                gpu_peak = max(gpu_peak, torch.cuda.max_memory_allocated() / 2**30)

            rec = {
                'idx': int(idx), 'id': int(r['id']),
                'answer_index': 'ABCD'.index(r['answer_choice']),
                'score_yes_minus_no': score,
                'logp_yes': ly, 'logp_no': ln,
                'raw_text': raw,
                'yes_tokens': [t for _, _, t in yes_ids],
                'no_tokens': [t for _, _, t in no_ids],
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fo.flush()
            done += 1
            if done % 20 == 0:
                el = time.time() - t0
                print(f'{done}/{len(df)} {el:.0f}s {el/done:.2f}s/q '
                      f'eta {el/done*(len(df)-done):.0f}s', flush=True)
    total = time.time() - t0
    print(f'done {done} in {total:.1f}s ({total/done:.3f}s/query), '
          f'gpu_peak={gpu_peak:.2f}GB, load={load_s:.1f}s', flush=True)
    meta = dict(model=args.model, mid=cfg['mid'], n=len(df), total_sec=total,
                sec_per_query=total / max(done, 1), load_sec=load_s,
                gpu_peak_gb=gpu_peak, max_pixels=args.max_pixels,
                forwards_per_query=1, out=out, env=C.env_info())
    C.save_json(meta, f'e1_meta_{args.model}.json')
    print('meta saved', flush=True)


if __name__ == '__main__':
    main()
