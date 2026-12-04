"""Full fine-tuning of Moshi on CoT sequences (Sec 2.2, A.2), FSDP2 on 2 GPUs.

torchrun --nproc_per_node=2 src/train/sft.py --data data/train --out ckpt/moshi_cot [--no_asr]
"""
import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from data import layout as L
from train.ckpt import export_bf16, load_resume, save_resume
from train.dataset import ChunkIndex, batches, collate


class Shell(torch.nn.Module):
    """Moshi's StreamingModule (abc.ABC + typing.Generic) breaks FSDP2's class swap; shard this wrapper instead."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)


def masked_ce(logits, target, mask, weights):
    ce = F.cross_entropy(logits[mask].float(), target[mask], reduction="none")
    w = weights[mask]
    return (ce * w).sum() / w.sum()


def compute_loss(model, codes, cb0_weight, text_pad_weight):
    """Moshi fine-tuning loss: text CE (PAD/EPAD down-weighted) + system-audio CE (semantic codebook up-weighted)."""
    out = model(codes)
    a_tgt = codes[:, 1:9]
    a_w = torch.ones_like(a_tgt, dtype=torch.float)
    a_w[:, 0] = cb0_weight
    audio_loss = masked_ce(out.logits, a_tgt, out.mask, a_w)
    t_tgt = codes[:, :1]
    t_w = torch.ones_like(t_tgt, dtype=torch.float)
    t_w[(t_tgt == L.PAD) | (t_tgt == L.EPAD)] = text_pad_weight
    text_loss = masked_ce(out.text_logits, t_tgt, out.text_mask, t_w)
    return text_loss + audio_loss, text_loss.detach(), audio_loss.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_asr", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--global_batch", type=int, default=128)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--cb0_weight", type=float, default=100.0)
    ap.add_argument("--text_pad_weight", type=float, default=0.5)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=1000)
    ap.add_argument("--export_at_end", type=int, default=1)
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="smoke tests")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    accum = args.global_batch // (args.mb * world)

    from moshi.models import loaders
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    info = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16")
    # fp32 master weights (bf16 updates at lr 4e-6 would round away), loaded straight to GPU
    model = loaders.get_moshi_lm(info.moshi_weights, lm_kwargs=info.lm_config, device=dev,
                                 dtype=torch.float32, lm_kwargs_overrides={"gradient_checkpointing": True})
    model.train()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for tr in (model.transformer, model.depformer):
        for i in range(len(tr.layers)):
            tr.layers[i] = Shell(tr.layers[i])
            fully_shard(tr.layers[i], mp_policy=mp)
    model = Shell(model)
    fully_shard(model, mp_policy=mp)
    torch.cuda.empty_cache()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    def lr_at(step):  # linear warmup, cosine to 0
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / (args.steps - args.warmup)))

    out = Path(args.out)
    start = load_resume(model, opt, out / "resume") if (out / "resume").exists() else 0
    index = ChunkIndex(args.data, holdout=args.holdout)
    if rank == 0:
        print(f"[sft] {len(index)} train samples, accum={accum}, start step {start}, no_asr={args.no_asr}",
              flush=True)
    it = batches(index, rank, world, args.mb, args.seed)
    for _ in range(start * accum):  # the iterator is deterministic: skip what was already trained on
        next(it)

    t0, done_this_run = time.time(), 0
    for step in range(start, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        tl_sum = al_sum = 0.0
        n_frames = 0
        for _ in range(accum):
            codes = collate([index.get(i, no_asr=args.no_asr) for i in next(it)]).to(dev, non_blocking=True)
            n_frames += int((codes[:, 0] >= 0).sum())
            loss, tl, al = compute_loss(model, codes, args.cb0_weight, args.text_pad_weight)
            (loss / accum).backward()
            tl_sum += tl.item() / accum
            al_sum += al.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done_this_run += 1

        if rank == 0 and (step + 1) % args.log_every == 0:
            dt = (time.time() - t0) / done_this_run
            print(f"[sft] step {step + 1}/{args.steps} text {tl_sum:.4f} audio {al_sum:.4f} gnorm {float(gn):.3f} "
                  f"lr {lr_at(step):.2e} frames/rank {n_frames} {dt:.2f}s/step "
                  f"eta {dt * (args.steps - step - 1) / 3600:.1f}h "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save_resume(model, opt, out / "resume", step + 1)
        if args.max_steps_this_run and done_this_run >= args.max_steps_this_run:
            break

    if args.export_at_end and (step + 1 == args.steps or args.max_steps_this_run):
        export_bf16(model, out / "final")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
