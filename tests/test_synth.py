from hw4.common import load_train, canon
from hw4.synth import generate


def test_synth_answers_canonical_and_formats_match_train():
    train = {r["statement"]: r["answer"] for r in load_train()}
    items = generate(30, 1, train)
    assert len(items) == 30 * 14
    assert all(canon(it["answer"]) == it["answer"] for it in items)
    assert not {it["statement"] for it in items} & set(train)


def test_formats_vs_train():
    """На перетині синтетики з train відповіді мають збігатися (перевірка наших генераторів)."""
    from hw4 import synth
    import random
    train = {r["statement"]: r["answer"] for r in load_train()}
    r = random.Random(0)
    checked = bad = 0
    for _ in range(20000):
        gen = r.choice(synth.GENERATORS)
        skill, st, ans = gen(r)
        if st in train:
            checked += 1
            a = canon(f"{ans.numerator}/{ans.denominator}") if hasattr(ans, "numerator") and not isinstance(ans, int) else canon(str(ans))
            bad += a != train[st]
    assert checked > 30 and bad == 0, (bad, checked)
