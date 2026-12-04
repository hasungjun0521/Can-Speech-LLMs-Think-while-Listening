"""Spoken response -> text: Mimi decode -> Silero VAD (pyannote is gated) -> Whisper large-v3.

Writes results/<name>/<task>.hyp.jsonl rows {id, response}; "" means no speech was detected.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()

    from moshi.models import loaders
    from silero_vad import get_speech_timestamps, load_silero_vad
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dev = torch.device("cuda")
    mimi = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_mimi(device=dev)
    mimi.set_num_codebooks(8)
    vad = load_silero_vad()
    proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    asr = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3",
                                                          torch_dtype=torch.float16).to(dev).eval()
    resample = torchaudio.transforms.Resample(24000, 16000)

    root = Path("results") / args.name
    for task in args.tasks.split(","):
        idx = root / f"{task}.jsonl"
        out_p = root / f"{task}.hyp.jsonl"
        done = {json.loads(l)["id"] for l in open(out_p)} if out_p.exists() else set()
        rows = [r for r in map(json.loads, open(idx)) if r["id"] not in done]
        for b0 in range(0, len(rows), args.bs):
            batch = rows[b0 : b0 + args.bs]
            speech = []
            for r in batch:
                codes = torch.from_numpy(np.load(root / task / f"{r['id']}.npz")["audio"].astype(np.int64))[None]
                with torch.no_grad():
                    wav = mimi.decode(codes.to(dev))[0, 0].float().cpu()
                # whole system channel: the base Moshi may start answering before the question ends
                w16 = resample(wav)
                ts = get_speech_timestamps(w16, vad, sampling_rate=16000)
                speech.append(w16[ts[0]["start"] : ts[-1]["end"]].numpy() if ts else None)
            # Whisper sees 30 s windows: split long responses and join the pieces
            pieces, owner = [], []
            for i, s in enumerate(speech):
                if s is not None:
                    for c in range(0, len(s), 16000 * 30):
                        pieces.append(s[c : c + 16000 * 30])
                        owner.append(i)
            texts = [""] * len(batch)
            for p0 in range(0, len(pieces), args.bs):
                feats = proc(pieces[p0 : p0 + args.bs], sampling_rate=16000, return_tensors="pt").input_features
                with torch.no_grad():
                    ids = asr.generate(feats.to(dev, torch.float16), language="en", task="transcribe")
                for i, t in zip(owner[p0 : p0 + args.bs], proc.batch_decode(ids, skip_special_tokens=True)):
                    texts[i] = (texts[i] + " " + t.strip()).strip()
            with open(out_p, "a") as f:
                for r, t in zip(batch, texts):
                    f.write(json.dumps({"id": r["id"], "response": t}) + "\n")
        print(f"[transcribe] {args.name} {task} done", flush=True)


if __name__ == "__main__":
    main()
