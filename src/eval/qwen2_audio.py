"""Qwen2-Audio-7B-Instruct baseline: spoken question in (voice-chat mode, no text prompt), text out."""
import argparse
import json
from pathlib import Path

import librosa
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--srqa", default="data/srqa")
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    mid = "Qwen/Qwen2-Audio-7B-Instruct"
    proc = AutoProcessor.from_pretrained(mid)
    proc.tokenizer.padding_side = "left"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
    sr = proc.feature_extractor.sampling_rate
    prompt = proc.apply_chat_template([{"role": "user", "content": [{"type": "audio", "audio_url": "q.wav"}]}],
                                      add_generation_prompt=True, tokenize=False)
    for task in args.tasks.split(","):
        wav_dir = Path(args.srqa) / "wav" / task
        out = Path("results/qwen2_audio") / f"{task}.hyp.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
        rows = [r for r in map(json.loads, open(Path(args.srqa) / f"{task}.jsonl")) if r["id"] not in done]
        for b0 in range(0, len(rows), args.bs):
            batch = rows[b0 : b0 + args.bs]
            audios = [librosa.load(wav_dir / f"{r['id']}.wav", sr=sr)[0] for r in batch]
            inp = proc(text=[prompt] * len(batch), audio=audios, sampling_rate=sr, return_tensors="pt",
                       padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=512, do_sample=False)
            resp = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)
            with open(out, "a") as f:
                for r, t in zip(batch, resp):
                    f.write(json.dumps({"id": r["id"], "response": t.strip()}) + "\n")
        print(f"[qwen2_audio] {task} done", flush=True)


if __name__ == "__main__":
    main()
