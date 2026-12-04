"""Text-LLM baselines (LLaMA2-7b-Chat, Gemma-7B-Instruct) on the spoken-style SRQA text questions."""
import argparse
import json
from pathlib import Path

from llm import vllm_runner

# official Llama-2-chat format; the ungated NousResearch copy ships no chat template
LLAMA2_TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST] ' + message['content'].strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'].strip() + ' ' + eos_token }}"
    "{% endif %}{% endfor %}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="arc_e,arc_c,siqa,piqa,gsm8k,llama_qs")
    ap.add_argument("--srqa", default="data/srqa")
    args = ap.parse_args()
    template = LLAMA2_TEMPLATE if "llama-2" in args.model.lower() else None
    for task in args.tasks.split(","):
        rows = [json.loads(l) for l in open(Path(args.srqa) / f"{task}.jsonl")]
        out = Path("results") / args.name / f"{task}.hyp.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        vllm_runner.run(rows, str(out), lambda r: r["question"], lambda r, t: {"id": r["id"], "response": t.strip()},
                        args.model, chat_template=template)


if __name__ == "__main__":
    main()
