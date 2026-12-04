"""Assemble Table 2 (ours vs. paper) from results/<name>/<task>.judge.jsonl."""
import json
from pathlib import Path

TASKS = ["arc_e", "arc_c", "siqa", "piqa", "gsm8k", "llama_qs"]
HEAD = ["ARC-E", "ARC-C", "SIQA", "PIQA", "GSM8K", "LLaMA-QS"]
ROWS = [  # (label, result dir, paper numbers)
    ("Helium (paper, not reproducible)", None, [79.6, 55.9, 51.0, 79.4, None, None]),
    ("LLaMA2-7b-Chat", "llama2_7b_chat", [63.7, 47.1, 13.4, 25.8, 29.4, 70.6]),
    ("Gemma-7B-Instruct", "gemma_7b_it", [82.5, 66.2, 18.3, 45.0, 43.1, 69.7]),
    ("Qwen2-Audio-7B-Instruct", "qwen2_audio", [59.1, 42.4, 21.9, 24.5, 18.1, 64.7]),
    ("Kimi-Audio-7B-Instruct", "kimi_audio", [83.0, 71.5, 32.9, 34.4, 15.7, 61.7]),
    ("Moshi (baseline)", "moshi_base", [30.2, 21.5, 22.8, 23.8, 8.7, 42.8]),
    ("Moshi + CoT (ours)", "moshi_cot", [77.7, 59.8, 56.1, 56.9, 16.1, 57.8]),
    ("  w/o Streaming User ASR", "moshi_cot_noasr", [55.8, 44.0, 50.1, 46.3, 12.2, 59.9]),
]


def acc(name, task):
    n = sum(1 for _ in open(Path("data/srqa") / f"{task}.jsonl"))
    res = map(json.loads, open(Path("results") / name / f"{task}.judge.jsonl"))
    return 100.0 * sum(r["judge_result"] == "<correct>" for r in res) / n


def fmt(x):
    return "–" if x is None else f"{x:.1f}"


def main():
    print("| Model | " + " | ".join(HEAD) + " |")
    print("|---|" + "---|" * len(HEAD))
    for label, name, paper in ROWS:
        ours = [acc(name, t) if name else None for t in TASKS]
        cells = [f"{fmt(o)} ({fmt(p)})" for o, p in zip(ours, paper)]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("\nCells: reproduced (paper). Judge: Llama-3.1-70B-Instruct-AWQ (paper: LLaMA-3.1-405B).")


if __name__ == "__main__":
    main()
