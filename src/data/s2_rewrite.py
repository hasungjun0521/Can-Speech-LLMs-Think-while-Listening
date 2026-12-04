"""Stage 2: spoken-friendly rewrite of question / answer / rationale (Sec 4.1, prompt A.6)."""
import argparse
import json
import re

from data.prompts import COT_REWRITE, fill
from llm import vllm_runner
from llm.json_util import parse_json_obj

_BAD = re.compile(r"[^A-Za-z0-9 ,.?!'\-:;%$]")  # A.6: no special characters in spoken Q/A
_LETTER_OPTS = re.compile(r"\bA, B(, C)?\b")
_SRC_OPTS = re.compile(r"(^|\n)\s*(\(?[A-E][).:]|- )|[Oo]ptions?:")


def clean_spoken(s):
    return re.sub(r"\s+", " ", _BAD.sub(" ", s.replace("\n", " "))).strip()


def postprocess(row, text):
    obj = parse_json_obj(text) or {}
    q, a, r = obj.get("converted_question"), obj.get("converted_answer"), obj.get("converted_rationale")
    if not all(isinstance(x, str) and x.strip() for x in (q, a, r)):
        return None
    q, a, r = clean_spoken(q), clean_spoken(a), re.sub(r"\s+", " ", r).strip()
    if not q or not a or len(q.split()) > 80 or len(a.split()) > 60 or len(r.split()) > 200:
        return None
    # the 8B rewriter invents "Is it A, B, C..." options for non-multiple-choice questions
    if _LETTER_OPTS.search(q) and not _SRC_OPTS.search(row["question"]):
        return None
    return {"id": row["id"], "task": row["task"], "question": q, "answer": a, "rationale": r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/cot_filtered.jsonl")
    ap.add_argument("--out", default="data/cot_rewritten.jsonl")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()

    rows = [json.loads(l) for i, l in enumerate(open(args.inp)) if i % args.nshard == args.shard]
    out = args.out if args.nshard == 1 else f"{args.out}.shard{args.shard}"
    vllm_runner.run(rows, out,
                    lambda r: fill(COT_REWRITE, question=r["question"], answer=r["answer"], reasoning=r["rationale"]),
                    postprocess, args.model)


if __name__ == "__main__":
    main()
