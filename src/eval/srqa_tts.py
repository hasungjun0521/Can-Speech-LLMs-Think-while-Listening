"""TTS for the SRQA questions with the same Kokoro voices as the training data."""
import argparse
import json
import random
from pathlib import Path

import soundfile as sf

from data.tts import KokoroTTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srqa", default="data/srqa")
    ap.add_argument("--tasks", default="arc_e,arc_c,piqa,siqa,gsm8k,llama_qs")
    args = ap.parse_args()
    tts = KokoroTTS()
    for task in args.tasks.split(","):
        out = Path(args.srqa) / "wav" / task
        out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(task)
        n = 0
        for r in map(json.loads, open(Path(args.srqa) / f"{task}.jsonl")):
            voice = rng.choice(tts.user_voices)  # drawn before the skip so voices stay stable on resume
            p = out / f"{r['id']}.wav"
            if p.exists():
                continue
            sf.write(p, tts.synth(r["question"], voice)[0], 24000)
            n += 1
        print(f"[srqa_tts] {task}: {n} new wavs", flush=True)


if __name__ == "__main__":
    main()
