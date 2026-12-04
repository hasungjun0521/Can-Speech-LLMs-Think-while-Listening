"""Stage 1: keep CoT-Collection samples whose question has <= 60 words (Sec 4.1)."""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="CoT_collection_en.json")
    ap.add_argument("--out", default="data/cot_filtered.jsonl")
    ap.add_argument("--max_words", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = json.load(open(args.src))
    kept = [{"id": k, "task": ex["task"], "question": ex["source"], "answer": ex["target"], "rationale": ex["rationale"]}
            for k, ex in raw.items() if len(ex["source"].split()) <= args.max_words]
    random.Random(args.seed).shuffle(kept)
    with open(args.out, "w") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"total={len(raw)} kept={len(kept)}")


if __name__ == "__main__":
    main()
