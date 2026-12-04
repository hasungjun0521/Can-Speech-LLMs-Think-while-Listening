"""Checkpoints that never hold the whole model in host RAM (jobs run with <= 32 GB).

resume: each rank streams its own FSDP shards (params + AdamW state) in ~1 GB safetensors files.
export: bf16 weights gathered tensor by tensor into ~2 GB files.
"""
import json
import re
import shutil
from pathlib import Path

import torch
import torch.distributed as dist

_CHUNK = 2**30


def _entries(model, opt):
    for name, p in model.named_parameters():
        yield f"{name}|p", p.data.to_local()
        st = opt.state.get(p)
        if st:
            yield f"{name}|exp_avg", st["exp_avg"].to_local()
            yield f"{name}|exp_avg_sq", st["exp_avg_sq"].to_local()
            yield f"{name}|step", st["step"].reshape(1)


def save_resume(model, opt, path, step):
    from safetensors.torch import save_file

    rank = dist.get_rank()
    tmp = path.with_name(path.name + ".tmp")  # written fully, then renamed over the old checkpoint
    if rank == 0:
        tmp.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    buf, size, n = {}, 0, 0
    for key, t in _entries(model, opt):
        buf[key] = t.detach().to("cpu", copy=True).contiguous()
        size += t.numel() * t.element_size()
        if size >= _CHUNK:
            save_file(buf, str(tmp / f"r{rank}_{n:04d}.safetensors"))
            buf, size, n = {}, 0, n + 1
    if buf:
        save_file(buf, str(tmp / f"r{rank}_{n:04d}.safetensors"))
    dist.barrier()
    if rank == 0:
        (tmp / "step.json").write_text(json.dumps({"step": step}))
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
        print(f"[ckpt] saved resume state at step {step} -> {path}", flush=True)
    dist.barrier()


def load_resume(model, opt, path):
    from safetensors.torch import load_file

    rank = dist.get_rank()
    meta = json.loads((path / "step.json").read_text())
    params = dict(model.named_parameters())
    for f in sorted(path.glob(f"r{rank}_*.safetensors")):
        for key, val in load_file(str(f), device="cpu").items():
            name, kind = key.rsplit("|", 1)
            p = params[name]
            if kind == "p":
                p.data.to_local().copy_(val)
                continue
            st = opt.state[p]
            if not st:  # AdamW creates its state lazily; build it with the sharded layout
                st["step"] = torch.zeros((), dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p.data)
                st["exp_avg_sq"] = torch.zeros_like(p.data)
            if kind == "step":
                st["step"].copy_(val.reshape(()))
            else:
                st[kind].to_local().copy_(val)
    dist.barrier()
    if rank == 0:
        print(f"[ckpt] resumed from step {meta['step']}", flush=True)
    return meta["step"]


def export_bf16(model, out, shard_bytes=2 * 2**30):
    from safetensors.torch import save_file

    rank = dist.get_rank()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    buf, size, n = {}, 0, 0
    for name, p in model.state_dict().items():
        t = p.full_tensor().to(torch.bfloat16)  # collective: every rank must call it
        if rank == 0:
            buf[re.sub(r"(^|\.)inner\.", r"\1", name)] = t.cpu().contiguous()  # drop the Shell wrappers
            size += t.numel() * t.element_size()
            if size >= shard_bytes:
                save_file(buf, str(out / f"model-{n:03d}.safetensors"))
                buf, size, n = {}, 0, n + 1
    if rank == 0:
        if buf:
            save_file(buf, str(out / f"model-{n:03d}.safetensors"))
        print(f"[ckpt] exported bf16 weights -> {out}", flush=True)
    dist.barrier()


def load_exported(model_dir, device="cuda"):
    from moshi.models import loaders
    from safetensors.torch import load_file

    info = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16")
    model = loaders.get_moshi_lm(None, lm_kwargs=info.lm_config, device="meta", dtype=torch.bfloat16)
    state = {}
    for f in sorted(Path(model_dir).glob("model-*.safetensors")):
        state.update(load_file(str(f), device=str(device)))
    model.load_state_dict(state, assign=True)
    return model.to(device).eval()
