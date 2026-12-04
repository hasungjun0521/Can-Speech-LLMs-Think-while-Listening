"""Batched streaming inference of (fine-tuned) Moshi on SRQA.

Writes results/<name>/<task>/<id>.npz (text tokens + system audio codes) and results/<name>/<task>.jsonl.
Forced decoding (Sec 2.2): PAD for the first lead + k frames, <start_cot> at q_end + k + 2 if the model
has not emitted it. The base Moshi instead gets EPAD there (Sec 2.1) if it is silent.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data import layout as L


def load_model(ckpt, device):
    from moshi.models import loaders

    if ckpt == "base":
        return loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_moshi(
            device=device, dtype=torch.bfloat16).eval()
    from train.ckpt import load_exported

    return load_exported(ckpt, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="'base' or an exported dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--srqa", default="data/srqa")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--lead", type=int, default=2)
    ap.add_argument("--max_new", type=int, default=700, help="frames generated after the question")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    is_base = args.ckpt == "base"

    from moshi.models import LMGen, loaders

    dev = torch.device("cuda")
    mimi = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_mimi(device=dev)
    mimi.set_num_codebooks(8)
    model = load_model(args.ckpt, dev)
    out_root = Path("results") / args.name

    for task in args.tasks.split(","):
        wav_dir = Path(args.srqa) / "wav" / task
        out_dir = out_root / task
        out_dir.mkdir(parents=True, exist_ok=True)
        idx_path = out_root / f"{task}.jsonl"
        done = {json.loads(l)["id"] for l in open(idx_path)} if idx_path.exists() else set()
        rows = [json.loads(l) for l in open(Path(args.srqa) / f"{task}.jsonl")]
        rows = [r for r in rows if r["id"] not in done]
        wavs = {r["id"]: sf.read(wav_dir / f"{r['id']}.wav", dtype="float32")[0] for r in rows}
        rows.sort(key=lambda r: len(wavs[r["id"]]))
        print(f"[infer] {args.name} {task}: {len(rows)} to do", flush=True)

        for b0 in range(0, len(rows), args.bs):
            batch = rows[b0 : b0 + args.bs]
            B = len(batch)
            q_end = torch.tensor([args.lead + int(np.ceil(len(wavs[r["id"]]) / L.FRAME)) for r in batch], device=dev)
            T = int(q_end.max()) + args.max_new
            x = torch.zeros(B, 1, T * L.FRAME)
            for i, r in enumerate(batch):
                w = torch.from_numpy(wavs[r["id"]])
                x[i, 0, args.lead * L.FRAME : args.lead * L.FRAME + len(w)] = w
            with torch.no_grad():
                user = mimi.encode(x.to(dev))
            # in training the model at frame t sees user frame t-1, so feed the user stream one frame late
            user = torch.cat([user[:, :, :1], user], dim=2)

            torch.manual_seed(args.seed + b0)
            state = {"t": 0, "started": torch.zeros(B, dtype=torch.bool, device=dev),
                     "finished_at": torch.full((B,), -1, dtype=torch.long, device=dev),
                     "last_text": torch.full((B,), L.PAD, dtype=torch.long, device=dev)}

            def logits_hook(logits):  # [B,1,1,V], edited in place before sampling
                t = state["t"]
                force = torch.full((B,), -1, dtype=torch.long, device=dev)
                if t < args.lead + args.k:
                    force[:] = L.PAD
                due = (q_end + args.k + 2 == t) & ~state["started"]
                if is_base:
                    force[due & (state["last_text"] == L.PAD)] = L.EPAD
                else:
                    force[due] = L.START_COT
                rows_f = force >= 0
                sel = logits[rows_f, 0, 0].fill_(-float("inf"))
                logits[rows_f, 0, 0] = sel.scatter_(1, force[rows_f][:, None], 0.0)

            def text_hook(tok):
                t = state["t"]
                if is_base:
                    state["started"] |= (t >= q_end) & (tok != L.PAD) & (tok != L.EPAD)
                else:
                    state["started"] |= tok == L.START_COT
                state["finished_at"][(tok == L.FINISH_ANS) & (state["finished_at"] < 0)] = t
                state["last_text"] = tok

            lm_gen = LMGen(model, temp=0.8, temp_text=0.7, top_k=250, top_k_text=25,
                           on_text_logits_hook=logits_hook, on_text_hook=text_hook)
            text_out, audio_out = [], []
            with torch.no_grad(), lm_gen.streaming(B):
                for s in range(T + 1):
                    state["t"] = s
                    out = lm_gen.step(user[:, :, s : s + 1])
                    if out is not None:  # holds frame s-1
                        text_out.append(out[:, 0, 0])
                        audio_out.append(out[:, 1:9, 0])
                    fin = state["finished_at"]
                    if not is_base and s > int(q_end.max()) and bool(((fin >= 0) & (s > fin + 25)).all()):
                        break
            text = torch.stack(text_out, 1).cpu().numpy()
            audio = torch.stack(audio_out, 2).cpu().numpy()
            with open(idx_path, "a") as f:
                for i, r in enumerate(batch):
                    np.savez_compressed(out_dir / f"{r['id']}.npz", text=text[i].astype(np.int16),
                                        audio=audio[i].astype(np.int16))
                    f.write(json.dumps({"id": r["id"], "q_end": int(q_end[i]),
                                        "finished_at": int(state["finished_at"][i]),
                                        "started": bool(state["started"][i])}) + "\n")
            print(f"[infer] {task} {b0 + B}/{len(rows)} T={T}", flush=True)


if __name__ == "__main__":
    main()
