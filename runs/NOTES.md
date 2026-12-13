# Нотатки прогонів (2026-12-10)

## E1, val = 313 задач, 4bit (повна таблиця: runs/summary.md)
| модель | direct | cot | pot |
|---|---|---|---|
| gemma-3-4b-it | 0.607 | 0.815 | 0.773 |
| MamayLM-Gemma-3-4B | 0.636 | 0.818 | 0.776 |

PoT: ~38 з 313 без відповіді — це помилки коду самої моделі (напр. `from fractions import gcd`), не парсера.

## E2, вчитель Qwen3-4B (n=2)
fit: 1182/1213 задач із перевіреним розв'язком → data/sft_fit.jsonl (2239 прикладів), data/shots.jsonl.
fit+synth: 2518/2613 → data/sft_fit_synth.jsonl (4724).

## few-shot (k=3, той самий skill, розв'язки вчителя з fit)
MamayLM: **0.888** (проти cot 0.818). Gemma: **0.888** (проти cot 0.815).

## E3, MamayLM + LoRA (data/sft_fit.jsonl, 2 епохи) — runs/lora_m_fit
val cot: **0.952** (проти найкращого промптингу 0.888). Дублікатів тверджень між val і тренувальними даними нема.
Лишаються: D-MUL10 (`n : 10^k` -> модель пише десятковий, а gold дріб), N-ROUND 0.67, поодинока арифметика.

## 21:37 — обидва Colab-воркери відключились (~20:40, ліміт GPU)
Втрачено: e3-m-fit-fewshot, e3-train-g-fit, e4 ще не стартував. Адаптер runs/lora_m_fit на ПК.
Фінальна модель: MamayLM + LoRA (val 0.952).
Черга без прив'язки до воркера: e5-check-val40 (мердж + звірка з val_ft_m_fit) -> e5-test-0..7 -> e4-train-m-synth.
Далі: python -m hw4.make_submission runs/test_ft_m_fit_*.jsonl

## 11.12 ~01:20 — submission 1 (ref 59674394)
submission.csv = test_ft_m_fit_0..7 (MamayLM+LoRA, cot greedy 4bit). Public **0.91479**; val було 0.952.
Лідерборд: 71 команда, медіана 0.99, вище за нас 64. Шарди двох воркерів однакові за стилем.
На val усі 15 помилок ft-моделі правильні хоча б в одному іншому прогоні, 9 — у базового pot.
Пробую pot2 (виправлений prompt запуску коду) на val: x-val-pot2-{ft,m,g}.


## 11.12 ~03:40 — submission2.csv (зібраний, НЕ відправлений)
Голосування: ft cot (primary) + base MamayLM pot + ft pot2 на розбіжностях; більшість, нічия -> primary.
val 0.9712 (проти 0.952; правило вибране серед багатьох на тих самих 313, тож оптимістично).
Test: пораховано шарди 0-2 з 6 (1782 задачі), 86 відповідей відрізняються від submission.csv. Решта — як у submission.csv.
w2 відключився ~03:03. Лишились e6-vote-3..5: будь-який новий воркер підхопить сам (heartbeat >10 хв -> requeue).
Зібрати: python -m hw4.vote merge --runs "runs/test_ft_m_fit_*.jsonl" "runs/test_m_pot_*.jsonl" "runs/test_ft_pot2_*.jsonl" --out runs/test_vote.jsonl
         python -m hw4.make_submission runs/test_vote.jsonl --out submission2.csv
