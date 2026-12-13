# RUNBOOK — HW4 (Gemma-3-4B / MamayLM-4B, укр. математика 5 кл.)

Мета: закрити всі пункти оцінювання мінімальним **відтворюваним** конвеєром, а не вигравати лідерборд.

## Що де покриває бали
| Бали | Що | Етап | Артефакт |
|---|---|---|---|
| Інференс і промптинг (2) | 2 моделі × ≥3 стратегії на одному val, accuracy по skill, помилки | E1 | `runs/val_*.jsonl`, `runs/summary.md` |
| Fine-tuning (3) | LoRA SFT, порівняння з найкращим промптингом, модель на HF + model card | E3 | `runs/merged_*`, HF repo |
| Бонус (+3) | дистиляція Qwen3→Gemma/Mamay + синтетика з виміряним ефектом | E2+E4 | абляція E3 vs E4 |
| Лідерборд (2) | submission.csv | E5 | `submission.csv` |
| Звіт + захист (3) | 1–2 стор., **пишеш сам** (AI для звіту заборонено) | — | README/GitHub Pages за шаблоном |

## Правила, які не можна порушити
- Відповіді на test дає ТІЛЬКИ gemma-3-4b-it або MamayLM-4B (базова/дотренована). Qwen3 — лише вчитель на train/синтетиці.
- Жодних Claude/GPT/Gemini для розв'язків, міток, даних. Код писати AI можна, **звіт — ні**.
- Не підбирати промпти/чекпойнти на test. test.csv читається лише в E5. (Усі порівняння — на `val` зі `split_train`.)
- Не використовувати генератори/копії публічного датасету. Наші генератори — `hw4/synth.py`, формулювання взято з train.
- Дозволений tool use (`pot`): код пише модель, ми лише виконуємо (`hw4/pot.py`).

## Colab-воркери (2 акаунти, T4)
1. У терміналі: `powershell -ExecutionPolicy Bypass -File colab\start_server.ps1` — сервер черги + тунель;
   генерує `colab/_state/w1.ipynb`, `w2.ipynb` (всередині токен — не публікувати).
2. У кожному акаунті Colab: Upload notebook → Runtime T4 → Secrets: `HF_TOKEN` (доступ ноутбуку увімкнути) → Run all.
3. HF: прийняти ліцензії `google/gemma-3-4b-it` та `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`.
4. Перезапуск сервера = новий URL → заново залити ноутбуки. Поки воркери рахують, не чіпати.

Керування (з кореня репо):
```
python -m colab.cli submit --name X --env infer|train|none [--worker w1] [--after ID] [--wait] --cmd "python -m hw4...."
python -m colab.cli status | log ID | wait ID | cancel ID
```
- Результати з `runs/` воркера повертаються в локальний `runs/` автоматично.
- Код (`hw4/`, `data/`) їде свіжий з кожним завданням. Інші вхідні файли: `--input "runs/*.jsonl"`.
- Змерджені ваги зберігати поза `runs/` (`--merged /content/models/g`): вони лишаються на тому ж воркері,
  тому навчання й оцінку став одним завданням (`train && infer`) або закріплюй `--worker`.

## Етапи (кожна команда = окремий прогін, результат у `runs/`)
Скорочення: `G=google/gemma-3-4b-it`, `M=INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, `Q=Qwen/Qwen3-4B`.

**E0 smoke** — `python -m hw4.infer --model $G --strategy cot --split val --limit 40 --out runs/smoke_g.jsonl`.
Перевір: `empty=0`, `unparsed` невеликий, acc ≈ 0.7–0.85.
**Точність на T4:** vLLM не запускає Gemma 3 у float16, bfloat16 на T4 нема, float32 не влазить, а bitsandbytes у
свіжому vLLM прибрано. Тому Gemma/MamayLM (базові й дотреновані) ідуть через `transformers` у 4-bit (`--quant 4bit`,
обчислення float32) — однаково для всіх порівнянь; про це треба сказати у звіті. Qwen3 (вчитель) — vLLM, float16.
Test на двох воркерах: `--shard 0/2` і `--shard 1/2`, потім склеїти jsonl.

**E1 промптинг (val)** — для `X` у `G M` і стратегій `direct cot pot selfcons fewshot`:
`python -m hw4.infer --model $X --strategy cot --split val --out runs/val_{g|m}_cot.jsonl`
(fewshot потребує `--shots_file data/shots.jsonl` з E2; selfcons = 8 семплів, більшість голосів).
Далі `python -m hw4.evaluate runs/val_*.jsonl --errors 3 > runs/summary.md`.

**E2 вчитель + дані** —
1. `python -m hw4.synth --n_per_skill 100 --out data/synth.jsonl`
2. `python -m hw4.infer --model $Q --qwen --strategy cot --split fit --n 2 --shard 0/2 --out runs/teacher_fit_0.jsonl` (і `1/2`)
3. те саме з `--split file --rows_file data/synth.jsonl` → `runs/teacher_synth_0.jsonl`, `_1`
4. `python -m hw4.build_sft --runs runs/teacher_fit_0.jsonl runs/teacher_fit_1.jsonl --out data/sft_fit.jsonl --shots_out data/shots.jsonl`
5. `python -m hw4.build_sft --runs runs/teacher_fit_0.jsonl runs/teacher_fit_1.jsonl runs/teacher_synth_0.jsonl runs/teacher_synth_1.jsonl --out data/sft_fit_synth.jsonl`
Порожні/короткі розв'язки відсіюються автоматично за збігом з еталоном.

**E3 fine-tuning (без синтетики)** — `--env train`: `python -m hw4.train_sft --base $G --data data/sft_fit.jsonl --out runs/lora_g --merged /content/models/g`; те саме для `$M`.
Потім `python -m hw4.infer --model /content/models/g --strategy cot --split val --out runs/val_g_sft.jsonl`.

**E4 абляція синтетики (бонус)** — те саме з `data/sft_fit_synth.jsonl` → `runs/val_g_sft_synth.jsonl`. Порівняти E3 vs E4 на тому ж val.

**E5 submission** — найкраща конфігурація (за val!) на test:
`python -m hw4.infer --model <best> --strategy cot --split test --out runs/test_best.jsonl` →
`python -m hw4.make_submission runs/test_best.jsonl --out submission.csv` → залити на Kaggle (до 5/день), вибрати 2 фінальні.
Опублікувати найкращу модель (`--push_to`, потрібен write-токен) на HF + model card (база, дані вкл. синтетику й вчителя Qwen3, гіперпараметри, val-accuracy).

## Відомі підводні камені
- Формат відповіді: `D-MUL10` для `n : 10^k` очікує **дріб** (`926 : 1000` → `463/500`), а для `десяткове × 10^k` — ціле/десяткове. Модель має цього навчитись із SFT (це в sft-даних); не латати regex-ами.
- `canon()` не розуміє змішані числа (`1 1/2`) — у train таких відповідей нема.
- Val малий (~310): різниці < 2–3 п.п. — шум; не вигадувати висновків з них.

Відновлення fine-tuned ваг на новому воркері (з адаптера):
`python -m hw4.merge_lora --adapter runs/lora_m_fit --out /content/models/m_fit` (`--env train`, `--input "runs/lora_m_fit/*"`).
Test рахувати шардами `--shard i/8`, далі `python -m hw4.make_submission runs/test_ft_m_fit_*.jsonl`.
