"""Промпти для стратегій: direct, cot, fewshot, pot (+ selfcons = cot з n>1)."""

COT_INSTR = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком українською, "
    "виконуй арифметику акуратно по розрядах. Наприкінці напиши остаточну відповідь "
    "одним числом без одиниць виміру у форматі «Відповідь: <число>». "
    "Десяткові дроби пиши з крапкою (17.7), звичайні дроби — як a/b у найпростішому вигляді."
)
DIRECT_INSTR = (
    "Розв'яжи задачу з математики для 5 класу. Не пиши міркувань, лише остаточну відповідь "
    "у форматі «Відповідь: <число>». Десяткові дроби пиши з крапкою (17.7), "
    "звичайні дроби — як a/b у найпростішому вигляді."
)
POT_INSTR = (
    "Розв'яжи задачу з математики для 5 класу, написавши короткий Python-код. "
    "Використовуй лише стандартну бібліотеку (fractions.Fraction для дробів, decimal.Decimal для десяткових). "
    "Код має закінчуватися рядком print(<результат>), що виводить лише число без одиниць виміру. "
    "Верни лише один блок ```python ... ```."
)

# pot2: уточнення після аналізу помилок pot на val (застарілі API, округлення, дроби)
POT2_INSTR = (
    POT_INSTR + " Python 3.12: gcd і lcm бери з модуля math (у fractions їх нема). "
    "Округлення «до десятків/сотень/тисяч» рахуй цілими числами: (n + h) // k * k, де k — розряд, h = k // 2. "
    "Якщо відповідь — дріб або результат ділення на 10, 100, 1000, виводь його як Fraction (a/b), не як float."
)


def build_messages(strategy, statement, shots=None):
    """Повертає список повідомлень (лише role=user/assistant — Gemma не має system)."""
    if strategy == "direct":
        return [{"role": "user", "content": f"{DIRECT_INSTR}\n\nЗадача: {statement}"}]
    if strategy in ("cot", "selfcons"):
        return [{"role": "user", "content": f"{COT_INSTR}\n\nЗадача: {statement}"}]
    if strategy == "pot2":
        return [{"role": "user", "content": f"{POT2_INSTR}\n\nЗадача: {statement}"}]
    if strategy == "pot":
        return [{"role": "user", "content": f"{POT_INSTR}\n\nЗадача: {statement}"}]
    if strategy == "fewshot":
        msgs = []
        for i, s in enumerate(shots or []):
            head = f"{COT_INSTR}\n\n" if i == 0 else ""
            msgs.append({"role": "user", "content": f"{head}Задача: {s['statement']}"})
            msgs.append({"role": "assistant", "content": s["solution"]})
        head = f"{COT_INSTR}\n\n" if not msgs else ""
        msgs.append({"role": "user", "content": f"{head}Задача: {statement}"})
        return msgs
    raise ValueError(strategy)


def sft_messages(statement):
    """Формат, у якому вчиться і запитується fine-tuned модель (той самий COT_INSTR)."""
    return build_messages("cot", statement)
