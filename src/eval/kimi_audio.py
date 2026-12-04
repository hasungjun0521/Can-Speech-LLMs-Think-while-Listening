"""Kimi-Audio-7B-Instruct baseline: spoken question in, greedy text out.

Runs in the `twlkimi` env with PYTHONPATH=ext/flash_attn_shim:ext/Kimi-Audio:src.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--srqa", default="data/srqa")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    import transformers.modeling_utils as mu
    import transformers.utils as tu

    # flash-attn has no Blackwell build here: ext/flash_attn_shim provides its API on SDPA, but transformers
    # only reports flash-attn as available for an installed wheel
    tu.is_flash_attn_2_available = lambda *a, **k: True
    mu.is_flash_attn_2_available = tu.is_flash_attn_2_available
    from kimia_infer.api.kimia import KimiAudio

    model = KimiAudio(model_path=snapshot_download("moonshotai/Kimi-Audio-7B-Instruct"), load_detokenizer=False)
    sp = {"audio_temperature": 0.8, "audio_top_k": 10, "text_temperature": 0.0, "text_top_k": 5,
          "audio_repetition_penalty": 1.0, "audio_repetition_window_size": 64,
          "text_repetition_penalty": 1.0, "text_repetition_window_size": 16}
    for task in args.tasks.split(","):
        out = Path("results/kimi_audio") / f"{task}.hyp.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
        with open(out, "a") as f:
            for r in map(json.loads, open(Path(args.srqa) / f"{task}.jsonl")):
                if r["id"] in done:
                    continue
                wav = Path(args.srqa) / "wav" / task / f"{r['id']}.wav"
                _, text = model.generate([{"role": "user", "message_type": "audio", "content": str(wav)}], **sp,
                                         output_type="text")
                f.write(json.dumps({"id": r["id"], "response": text.strip()}) + "\n")
        print(f"[kimi_audio] {task} done", flush=True)


if __name__ == "__main__":
    main()
