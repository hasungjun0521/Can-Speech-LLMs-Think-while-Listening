"""SRQA text side: load the source benchmarks and LLM-rewrite them to spoken form (A.6 prompts).

Writes data/srqa/<task>.jsonl {id, task, question, answer}; audio comes from srqa_tts.py.
"""
import argparse
import json
import re
from pathlib import Path

from data.prompts import ARC_C, ARC_E, PIQA, SIQA, fill
from data.s2_rewrite import clean_spoken
from llm import vllm_runner
from llm.json_util import parse_json_obj


def _pq(repo, path, revision=None):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision=revision)).to_dict("records")


def load_arc(cfg):
    rows = []
    for ex in _pq("allenai/ai2_arc", f"{cfg}/test-00000-of-00001.parquet"):
        labels, texts = list(ex["choices"]["label"]), list(ex["choices"]["text"])
        rows.append({"id": ex["id"], "raw_q": ex["question"], "answer": texts[labels.index(ex["answerKey"])],
                     "options": "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))})
    return rows


def load_piqa():
    # the HF repos for PIQA/SIQA are loading scripts; their parquet conversions live on refs/convert/parquet
    return [{"id": f"piqa-{i}", "goal": ex["goal"], "option1": ex["sol1"], "option2": ex["sol2"],
             "answer": [ex["sol1"], ex["sol2"]][int(ex["label"])]}
            for i, ex in enumerate(_pq("ybisk/piqa", "plain_text/validation/0000.parquet", "refs/convert/parquet"))]


def load_siqa():
    ds = _pq("allenai/social_i_qa", "default/validation/0000.parquet", "refs/convert/parquet")
    return [{"id": f"siqa-{i}", "context": ex["context"], "question": ex["question"],
             "option1": ex["answerA"], "option2": ex["answerB"], "option3": ex["answerC"],
             "answer": [ex["answerA"], ex["answerB"], ex["answerC"]][int(ex["label"]) - 1]}
            for i, ex in enumerate(ds)]


def load_gsm8k():
    return [{"id": f"gsm8k-{i}", "question": ex["question"], "answer": ex["answer"].split("####")[-1].strip().replace(",", "")}
            for i, ex in enumerate(_pq("openai/gsm8k", "main/test-00000-of-00001.parquet"))]


def load_llama_qs():
    return [{"id": f"lqs-{i}", "question": ex["question"], "answer": ex["answer"]}
            for i, ex in enumerate(_pq("fixie-ai/llama-questions", "data/test-00000-of-00001.parquet"))]


def mentions_all_options(q, options):
    q = q.lower()
    return all(any(w in q for w in re.findall(r"[a-z']{4,}", o.lower())[:3]) or o.lower() in q for o in options)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/srqa")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--tasks", default="arc_e,arc_c,piqa,siqa,gsm8k,llama_qs")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks.split(","):
        out = out_dir / f"{task}.jsonl"
        if task in ("gsm8k", "llama_qs"):
            # no rewrite prompt is given for these; the Table 7 examples are the original questions
            rows = load_gsm8k() if task == "gsm8k" else load_llama_qs()
            with open(out, "w") as f:
                for r in rows:
                    q = re.sub(r"\s+", " ", r["question"]).strip()
                    f.write(json.dumps({"id": r["id"], "task": task, "question": q, "answer": r["answer"]}) + "\n")
            print(task, len(rows))
            continue

        if task in ("arc_e", "arc_c"):
            rows = load_arc("ARC-Easy" if task == "arc_e" else "ARC-Challenge")
            tmpl = ARC_E if task == "arc_e" else ARC_C

            def build(r, tmpl=tmpl):
                return fill(tmpl, question=r["raw_q"], options_str=r["options"])

            def post(r, text, task=task):
                q = (parse_json_obj(text) or {}).get("converted_question")
                if not isinstance(q, str) or not q.strip():
                    return None
                return {"id": r["id"], "task": task, "question": clean_spoken(q), "answer": r["answer"]}
        else:
            rows = load_piqa() if task == "piqa" else load_siqa()
            tmpl = PIQA if task == "piqa" else SIQA

            def build(r, tmpl=tmpl):
                return fill(tmpl, **{k: v for k, v in r.items() if k != "id"})

            def post(r, text, task=task):
                obj = parse_json_obj(text) or {}
                q, a = obj.get("converted_goal"), obj.get("converted_answer")
                if not isinstance(q, str) or not q.strip() or not isinstance(a, str):
                    return None
                q = clean_spoken(q)
                if task == "siqa":
                    # the 8B rewriter often drops SIQA options/context: require every option,
                    # and judge against the original option text
                    if not mentions_all_options(q, [r["option1"], r["option2"], r["option3"]]):
                        return None
                    return {"id": r["id"], "task": task, "question": q, "answer": r["answer"],
                            "answer_spoken": clean_spoken(a)}
                return {"id": r["id"], "task": task, "question": q, "answer": clean_spoken(a), "answer_raw": r["answer"]}

        vllm_runner.run(rows, str(out), build, post, args.model, max_tokens=400, retries=4 if task == "siqa" else 1)
        if task == "siqa":  # items the LLM never got right fall back to a fixed template
            done = {json.loads(l)["id"] for l in open(out)}
            todo = [r for r in rows if r["id"] not in done]
            with open(out, "a") as f:
                for r in todo:
                    q = clean_spoken(f"{r['context']} {r['question']} Would it be {r['option1']}, "
                                     f"{r['option2']}, or {r['option3']}?")
                    f.write(json.dumps({"id": r["id"], "task": task, "question": q, "answer": r["answer"],
                                        "template": True}) + "\n")
            print(f"siqa: {len(done)} LLM rewrites kept, {len(todo)} template fallbacks", flush=True)


if __name__ == "__main__":
    main()
