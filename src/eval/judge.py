"""LLM judge (prompt A.6): results/<name>/<task>.hyp.jsonl -> <task>.judge.jsonl.

The paper uses LLaMA-3.1-405B; 70B AWQ is the largest Llama-3.1 that fits our GPUs.
Accuracy = #<correct> / #questions, so missing or unanswered items count as wrong.
"""
import argparse
import json
from pathlib import Path

from data.prompts import JUDGE, fill
from llm import vllm_runner
from llm.json_util import parse_json_obj

RESULTS = ("<correct>", "<incorrect>", "<no_final_answer>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True, help="comma-separated result dirs")
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--srqa", default="data/srqa")
    ap.add_argument("--model", default="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4")
    args = ap.parse_args()

    for name in args.names.split(","):
        for task in args.tasks.split(","):
            hyp_p = Path("results") / name / f"{task}.hyp.jsonl"
            qa = {r["id"]: r for r in map(json.loads, open(Path(args.srqa) / f"{task}.jsonl"))}
            hyps = {h["id"]: h["response"] for h in map(json.loads, open(hyp_p))}
            rows = [{"id": i, "q": qa[i]["question"], "gt": qa[i]["answer"], "resp": hyps[i]} for i in hyps]
            out_p = Path("results") / name / f"{task}.judge.jsonl"

            def build(r):
                resp = r["resp"] or "(silence)"
                if len(resp) > 12000:  # runaway generations overflow the judge context; the answer is usually last
                    resp = resp[:4000] + " ... " + resp[-8000:]
                return fill(JUDGE, question=r["q"], gt_answer=r["gt"], model_output=resp)

            def post(r, text):
                if not r["resp"].strip():
                    return {"id": r["id"], "model_final_answer": "<no_final_answer>", "judge_result": "<no_final_answer>"}
                obj = parse_json_obj(text)
                if not obj or obj.get("judge_result") not in RESULTS:
                    return None
                return {"id": r["id"], "model_final_answer": obj.get("model_final_answer"),
                        "judge_result": obj["judge_result"]}

            vllm_runner.run(rows, str(out_p), build, post, args.model, max_tokens=128, gpu_mem=0.9,
                            max_model_len=8192)
            res = [json.loads(l) for l in open(out_p)]
            acc = 100.0 * sum(r["judge_result"] == "<correct>" for r in res) / len(qa)
            print(f"[judge] {name} {task}: {acc:.1f}% ({len(res)}/{len(qa)} judged)", flush=True)


if __name__ == "__main__":
    main()
