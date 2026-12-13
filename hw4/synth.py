"""Власні генератори синтетичних задач (формулювання взято з train.csv; тест не використовується).

Відповіді рахує цей код — вони лише ВЕРИФІКУЮТЬ розв'язки, які пише модель-вчитель (Qwen3),
у тестовому інференсі цей код не бере участі.
Запуск: python -m hw4.synth --n_per_skill 150 --out data/synth.jsonl
"""
import argparse
import math
import random
from decimal import Decimal
from fractions import Fraction

from .common import canon, dump_jsonl


def dec_str(x):
    return str(x).replace(".", ",")


def g_add(r):
    a, b = r.randint(100, 999), r.randint(100, 999)
    return "N-ADD-MULTI", f"Обчисли: {a} + {b}", a + b


def g_sub(r):
    a = r.randint(200, 999); b = r.randint(100, a - 1)
    return "N-SUB-MULTI", f"Обчисли: {a} - {b}", a - b


def g_mul(r):
    a, b = r.randint(11, 99), r.randint(11, 99)
    return "N-MUL-MULTI", f"Обчисли: {a} × {b}", a * b


def g_div(r):
    b = r.randint(2, 9); q = r.randint(1000, 9999)
    return "N-DIV-MULTI", f"Обчисли: {q * b} : {b}", q


def _dec(r, places):
    return Decimal(r.randint(10 ** places, 99 * 10 ** places)).scaleb(-places)


def g_dadd(r):
    a, b = _dec(r, r.choice([1, 2])), _dec(r, r.choice([1, 2]))
    return "D-ADD", f"Обчисли: {dec_str(a)} + {dec_str(b)}", a + b


def g_dsub(r):
    a, b = _dec(r, r.choice([1, 2])), _dec(r, r.choice([1, 2]))
    if a < b:
        a, b = b, a
    return "D-SUB", f"Обчисли: {dec_str(a)} - {dec_str(b)}", a - b


def g_mul10(r):
    k = r.choice([10, 100, 1000])
    if r.random() < 0.6:
        a = _dec(r, r.choice([1, 2, 3]))
        return "D-MUL10", f"Обчисли: {dec_str(a)} × {k}", a * k
    n = r.randint(20, 999)
    return "D-MUL10", f"Обчисли: {n} : {k}", Fraction(n, k)


def g_round(r):
    place, name = r.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    n = r.randint(1000, 999999)
    ans = int(Decimal(n) / place + Decimal("0.5")) * place  # півціле вгору
    return "N-ROUND", f"Округли число {n} до {name}.", ans


def g_reduce(r):
    g = r.randint(2, 12); a, b = r.sample(range(1, 13), 2)
    if math.gcd(a, b) != 1 or a == b:
        a, b = 3, 7
    num, den = a * g, b * g
    if r.random() < 0.5:
        return "F-REDUCE", f"Скороти дріб {num}/{den} повністю. Який чисельник має скорочений дріб?", a
    return "F-REDUCE", f"На яке найбільше число можна скоротити дріб {num}/{den}?", g


def g_order(r):
    a, b, c = r.randint(10, 99), r.randint(2, 12), r.randint(2, 12)
    op = r.choice(["+", "-"])
    if op == "-" and a < b * c:
        a = b * c + r.randint(1, 30)
    return "N-ORDER", f"Обчисли: {a} {op} {b} × {c}", a + b * c if op == "+" else a - b * c


def g_gcd(r):
    g = r.randint(2, 12); a, b = r.sample(range(2, 12), 2)
    x, y = a * g, b * g
    return "N-GCD", f"Знайди найбільший спільний дільник чисел {x} і {y}.", math.gcd(x, y)


def g_lcm(r):
    x, y = r.sample(range(4, 40), 2)
    return "N-LCM", f"Знайди найменше спільне кратне чисел {x} і {y}.", math.lcm(x, y)


def g_divrem(r):
    a, b = r.randint(50, 200), r.randint(3, 12)
    return "N-DIVREM", f"Знайди остачу від ділення {a} на {b}.", a % b


def g_power(r):
    a = r.randint(2, 15); e = 2 if a > 6 else r.choice([2, 3])
    sup = {2: "²", 3: "³"}[e]
    c = r.randint(1, 20)
    return "N-POWER", f"Обчисли: {a}{sup} + {c}", a ** e + c


GENERATORS = [g_add, g_sub, g_mul, g_div, g_dadd, g_dsub, g_mul10, g_round, g_reduce, g_order,
              g_gcd, g_lcm, g_divrem, g_power]


def generate(n_per_skill, seed=0, forbidden_statements=()):
    """forbidden_statements — тексти val/fit train-задач, щоб синтетика їх не дублювала."""
    r = random.Random(seed)
    seen = set(forbidden_statements)
    out = []
    for gen in GENERATORS:
        got, tries = 0, 0
        while got < n_per_skill and tries < n_per_skill * 50:
            tries += 1
            skill, st, ans = gen(r)
            if st in seen:
                continue
            seen.add(st)
            a = canon(str(ans)) if not isinstance(ans, Fraction) else canon(f"{ans.numerator}/{ans.denominator}")
            out.append({"id": f"syn{len(out):05d}", "skill": skill, "statement": st, "answer": a})
            got += 1
    return out


def main():
    from .common import load_train
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_skill", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synth.jsonl")
    args = ap.parse_args()
    items = generate(args.n_per_skill, args.seed, [x["statement"] for x in load_train()])
    dump_jsonl(args.out, items)
    print(f"{len(items)} synthetic problems -> {args.out}")


if __name__ == "__main__":
    main()
