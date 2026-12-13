"""Інференс: python -m hw4.infer --model M --strategy S --split val|fit|test|file --out runs/x.jsonl

Gemma/MamayLM -> transformers (4bit), Qwen3-вчитель (--qwen) -> vLLM. Для fine-tuned моделі передавай шлях
до змерджених ваг (або HF repo id).
"""
import argparse
import collections
import random

from .backends import generate_hf, generate_vllm
from .common import (canon, dump_jsonl, extract_answer, load_jsonl, load_test, load_train,
                     split_train)
from .pot import pot_answer
from .prompts import build_messages


def pick_shots(skill, problem_id, k, shots_pool):
    """k прикладів того ж skill з перевіреними розв'язками (shots_pool: [{id,skill,statement,solution}])."""
    cands = [s for s in shots_pool if s["skill"] == skill and s["id"] != problem_id]
    return random.Random(problem_id).sample(cands, min(k, len(cands)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", required=True, choices=["direct", "cot", "fewshot", "pot", "pot2", "selfcons"])
    ap.add_argument("--split", required=True, choices=["val", "test", "fit", "file"])
    ap.add_argument("--rows_file", help="для --split file: jsonl з id,skill,statement,answer (синтетика)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1, help="к-сть семплів (selfcons: 8)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--shots_file", help="jsonl з перевіреними розв'язками для fewshot")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n — рахувати лише i-ту частину (два воркери на test)")
    ap.add_argument("--qwen", action="store_true", help="вчитель Qwen3: vLLM, float16, без thinking")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit"], help="квантування для Gemma/MamayLM")
    ap.add_argument("--batch", type=int, default=24, help="к-сть послідовностей у батчі (transformers)")
    ap.add_argument("--max_len", type=int, default=3072, help="довжина контексту (vLLM)")
    args = ap.parse_args()

    fit, val = split_train(load_train())
    rows = load_jsonl(args.rows_file) if args.split == "file" else {"val": val, "fit": fit, "test": load_test()}[args.split]
    if args.limit:
        rows = rows[: args.limit]
    shard, n_shards = map(int, args.shard.split("/"))
    rows = rows[shard::n_shards]
    n = 8 if args.strategy == "selfcons" and args.n == 1 else args.n
    temp = args.temperature if args.temperature is not None else (0.7 if n > 1 else 0.0)

    shots_pool = load_jsonl(args.shots_file) if args.shots_file else []
    convs = []
    for r in rows:
        shots = pick_shots(r["skill"], r["id"], args.k, shots_pool) if args.strategy == "fewshot" else None
        convs.append(build_messages(args.strategy, r["statement"], shots))

    if args.qwen:
        completions = generate_vllm(args.model, convs, n, temp, args.max_tokens, args.max_len, no_think=True)
    else:
        completions = generate_hf(args.model, convs, n, temp, args.max_tokens, args.quant, args.batch)

    items = []
    parse = pot_answer if args.strategy in ("pot", "pot2") else extract_answer
    for r, comps in zip(rows, completions):
        votes = [a for a in (parse(c) for c in comps) if a is not None]
        pred = collections.Counter(votes).most_common(1)[0][0] if votes else None
        items.append({"id": r["id"], "skill": r["skill"], "statement": r["statement"],
                      "gold": canon(r.get("answer")) if r.get("answer") else None,
                      "pred": pred, "completions": comps})
    dump_jsonl(args.out, items)
    empty = sum(1 for it in items if not any(c.strip() for c in it["completions"]))
    done = [it for it in items if it["gold"]]
    acc = sum(it["pred"] == it["gold"] for it in done) / len(done) if done else float("nan")
    quant = "float16" if args.qwen else args.quant
    print(f"{args.model} {args.strategy} {args.split} {quant}: n={len(items)} empty={empty} "
          f"unparsed={sum(it['pred'] is None for it in items)} acc={acc:.4f}")


if __name__ == "__main__":
    main()
