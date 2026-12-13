from hw4.common import canon, extract_answer, load_train, split_train, accuracy_by_skill


def test_canon():
    assert canon("17,7") == "17.7"
    assert canon("3.50") == "3.5"
    assert canon("1 220") == "1220"
    assert canon("6/4") == "3/2"
    assert canon("4/2") == "2"
    assert canon("0,5") == "0.5"
    assert canon("12.0") == "12"
    assert canon("abc") is None
    assert canon("5/0") is None


def test_extract():
    assert extract_answer("... Відповідь: 1 220 грн") == "1220"
    assert extract_answer("Відповідь: 7,50\nВідповідь: 8,5") == "8.5"
    assert extract_answer("рахуємо 3 + 4 = 7") == "7"
    assert extract_answer("Відповідь: 9/12.") == "3/4"
    assert extract_answer("немає чисел") is None


def test_gold_canonical():
    for r in load_train():
        assert canon(r["answer"]) == r["answer"], r


def test_split_stable():
    fit, val = split_train(load_train())
    assert {r["id"] for r in fit}.isdisjoint(r["id"] for r in val)
    assert len(fit) + len(val) == 1526
    assert len({r["skill"] for r in val}) == 29
    assert split_train(load_train())[1] == val
    ov, per, tot = accuracy_by_skill(val, {r["id"]: canon(r["answer"]) for r in val})
    assert ov == 1.0
