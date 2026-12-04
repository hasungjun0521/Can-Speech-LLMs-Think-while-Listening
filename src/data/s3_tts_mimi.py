"""Stage 3: TTS -> sequence layout -> Mimi encoding of both audio channels.

Writes chunks data/train/s{shard}_c{chunk:04d}.npy, int16 [18, sum_T]:
row 0 text monologue, rows 1-8 system audio, rows 9-16 user audio, row 17 role (layout.R_*),
plus a .json with offsets and per-sample info (written last, so it marks the chunk complete).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from data import layout as L
from data.tts import KokoroTTS


def load_rows(path, shard, nshard):
    """All stage-2 shards (path.shard*), sorted by id, then re-split into this stage's shards."""
    paths = sorted(Path(path).parent.glob(Path(path).name + ".shard*"))
    return sorted((json.loads(l) for p in paths for l in open(p)), key=lambda r: r["id"])[shard::nshard]


@torch.no_grad()
def mimi_encode(mimi, wavs):
    x = torch.zeros(len(wavs), 1, max(len(w) for w in wavs))
    for i, w in enumerate(wavs):
        x[i, 0, : len(w)] = torch.from_numpy(w)
    codes = mimi.encode(x.cuda())  # [B, 8, T]; causal, so right padding does not leak
    return [codes[i, :, : len(w) // L.FRAME].to(torch.int16).cpu().numpy() for i, w in enumerate(wavs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/cot_rewritten.jsonl")
    ap.add_argument("--out_dir", default="data/train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--mimi_bs", type=int, default=16)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max_T", type=int, default=1000)
    args = ap.parse_args()

    from moshi.models import loaders

    info = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16")
    mimi = info.get_mimi(device="cuda")
    mimi.set_num_codebooks(8)
    sp = info.get_text_tokenizer()
    tts = KokoroTTS()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.inp, args.shard, args.nshard)
    n_chunks = math.ceil(len(rows) / args.chunk)
    print(f"[s3] shard {args.shard}: {len(rows)} rows, {n_chunks} chunks", flush=True)

    for c in range(n_chunks):
        base = out_dir / f"s{args.shard}_c{c:04d}"
        if base.with_suffix(".json").exists():
            continue
        t0 = time.time()
        rng = random.Random(f"{args.shard}-{c}")
        built, n_skip = [], 0
        for r in rows[c * args.chunk : (c + 1) * args.chunk]:
            voice = rng.choice(tts.user_voices)
            q, a = tts.synth(r["question"], voice), tts.synth(r["answer"], tts.system_voice)
            lay = None
            if q and a:
                (q_audio, q_words), (a_audio, a_words) = q, a
                lay = L.build_layout(sp, q_words, math.ceil(len(q_audio) / L.FRAME), r["rationale"], a_words,
                                     math.ceil(len(a_audio) / L.FRAME), k=args.k, lead=rng.randint(1, 4),
                                     max_T=args.max_T)
            if lay is None:  # empty TTS or longer than max_T
                n_skip += 1
                continue
            user = np.zeros(lay.T * L.FRAME, np.float32)
            user[lay.q_start * L.FRAME : lay.q_start * L.FRAME + len(q_audio)] = q_audio
            system = np.zeros(lay.T * L.FRAME, np.float32)
            system[lay.a_start * L.FRAME : lay.a_start * L.FRAME + len(a_audio)] = a_audio
            built.append((r, lay, user, system, voice))

        arrays, meta = [], []
        for i in range(0, len(built), args.mimi_bs):
            b = built[i : i + args.mimi_bs]
            u = mimi_encode(mimi, [x[2] for x in b])
            s = mimi_encode(mimi, [x[3] for x in b])
            for (r, lay, _, _, voice), uc, sc in zip(b, u, s):
                arrays.append(np.concatenate([lay.text[None], sc, uc, lay.role[None]]).astype(np.int16))
                meta.append({"id": r["id"], "task": r["task"], "T": lay.T, "q_start": lay.q_start,
                             "q_end": lay.q_end, "cot_start": lay.cot_start, "a_start": lay.a_start,
                             "voice": voice})
        offsets = np.cumsum([0] + [m["T"] for m in meta]).tolist()
        np.save(base.with_suffix(".npy"), np.concatenate(arrays, axis=1))
        with open(base.with_suffix(".json"), "w") as f:
            json.dump({"offsets": offsets, "samples": meta, "skipped": n_skip}, f)
        print(f"[s3] chunk {c + 1}/{n_chunks}: {len(meta)} ok, {n_skip} skipped, "
              f"{time.time() - t0:.0f}s, frames {offsets[-1]}", flush=True)


if __name__ == "__main__":
    main()
