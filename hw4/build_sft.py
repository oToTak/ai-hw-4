"""Відфільтрувати розв'язки вчителя: лишити лише ті, чия відповідь збігається з еталоном.

python -m hw4.build_sft --runs runs/teacher_fit.jsonl runs/teacher_synth.jsonl --out data/sft.jsonl [--max_per_problem 2]
Формат виходу: {"id","skill","messages":[user,assistant]} — assistant закінчується 'Відповідь: X'.
"""
import argparse
import re

from .common import canon, dump_jsonl, extract_answer, load_jsonl
from .prompts import sft_messages


# Qwen3 інколи вставляє в український текст тайські/китайські/арабські тощо літери — такі розв'язки не беремо
FOREIGN = re.compile("[\u0590-\u06ff\u0900-\u0e7f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def clean(text):
    """Обрізати все після першого 'Відповідь: X' і привести фінальний рядок до канонічного числа."""
    m = re.search(r"Відповідь\s*:\s*[^\n]*", text)
    if not m or FOREIGN.search(text):
        return None
    body = text[: m.start()].rstrip()
    ans = extract_answer(m.group(0))
    return f"{body}\n\nВідповідь: {ans}" if ans else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_per_problem", type=int, default=2)
    ap.add_argument("--max_chars", type=int, default=2500)
    ap.add_argument("--shots_out", help="додатково: jsonl {id,skill,statement,solution} для few-shot")
    args = ap.parse_args()
    out, kept_problems, total = [], 0, 0
    for path in args.runs:
        for it in load_jsonl(path):
            total += 1
            good, seen = [], set()
            for c in it["completions"]:
                c2 = clean(c)
                if c2 and len(c2) <= args.max_chars and extract_answer(c2) == it["gold"] and c2 not in seen:
                    good.append(c2); seen.add(c2)
            good.sort(key=len)  # коротші розв'язки — менше шансів на «шум»
            for c2 in good[: args.max_per_problem]:
                out.append({"id": it["id"], "skill": it["skill"],
                            "messages": sft_messages(it["statement"]) + [{"role": "assistant", "content": c2}]})
            kept_problems += bool(good)
    dump_jsonl(args.out, out)
    if args.shots_out:
        first = {}
        for x in out:
            first.setdefault(x["id"], x)
        dump_jsonl(args.shots_out, [{"id": i, "skill": x["skill"], "statement": x["messages"][0]["content"].split("Задача: ", 1)[1],
                                     "solution": x["messages"][1]["content"]} for i, x in first.items()])
    print(f"problems with >=1 verified solution: {kept_problems}/{total}; sft examples: {len(out)}")


if __name__ == "__main__":
    main()
