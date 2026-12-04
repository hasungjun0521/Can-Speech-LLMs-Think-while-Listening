"""Resumable vLLM batch runner: rows (with "id") -> JSONL.

postprocess(row, text) returns the output dict or None; None rows are retried with sampling
`retries` times, then dropped.
"""
import json
import os

BATCH = 4096
_LLM = None  # (model, vllm.LLM), reused across calls in one process


def run(rows, out_path, build_prompt, postprocess, model, max_tokens=512, gpu_mem=0.85,
        max_model_len=4096, chat_template=None, retries=1):
    from vllm import LLM, SamplingParams

    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"[vllm_runner] {len(done)} done, {len(todo)} to go -> {out_path}", flush=True)
    if not todo:
        return

    global _LLM
    if _LLM is None or _LLM[0] != model:
        _LLM = (model, LLM(model=model, gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                           enable_prefix_caching=True))
    llm = _LLM[1]

    def chat(prompts, sp):
        outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], sp, use_tqdm=False,
                        chat_template=chat_template)
        return [o.outputs[0].text for o in outs]

    n_fail = 0
    with open(out_path, "a") as fout:
        for i in range(0, len(todo), BATCH):
            chunk = todo[i : i + BATCH]
            texts = chat([build_prompt(r) for r in chunk], SamplingParams(temperature=0.0, max_tokens=max_tokens))
            res = [postprocess(r, t) for r, t in zip(chunk, texts)]
            for attempt in range(retries):
                retry = [j for j, x in enumerate(res) if x is None]
                if not retry:
                    break
                sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=max_tokens, seed=attempt)
                for j, t in zip(retry, chat([build_prompt(chunk[j]) for j in retry], sp)):
                    res[j] = postprocess(chunk[j], t)
            for x in res:
                if x is None:
                    n_fail += 1
                else:
                    fout.write(json.dumps(x, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[vllm_runner] {min(i + BATCH, len(todo))}/{len(todo)} (failed {n_fail})", flush=True)
