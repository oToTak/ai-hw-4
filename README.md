# HW4: шкільна математика 5 класу українською (Gemma-3-4B / MamayLM-4B)

Код і дані для домашньої роботи HW4 курсу UCU AI 2026. Текст звіту — у `docs/` (публікується через GitHub Pages).

## Посилання

- Звіт: https://ototak.github.io/ai-hw-4/ (потрібно ввімкнути Pages: Settings → Pages → Branch `main`, папка `/docs`)
- Модель на Hugging Face (LoRA-адаптер до MamayLM-4B, з model card): https://huggingface.co/TeoTal/mamaylm-math5-lora

## Фінальні файли submission

| Файл | Що це | Kaggle |
|---|---|---|
| `submission.csv` | fine-tuned MamayLM, cot, greedy | відправлено (public 0.91479, private 0.91696) |
| `submission2.csv` | голосування кількох прогонів; на test пораховано 3 з 6 частин | не відправлено |

## Структура

| Шлях | Вміст |
|---|---|
| `hw4/` | код: `infer.py` (промптинг/інференс), `evaluate.py`, `synth.py` (генератор синтетики), `build_sft.py`, `train_sft.py` (LoRA SFT), `merge_lora.py`, `make_submission.py`, `vote.py`, `pot.py` |
| `data/` | `sft_fit.jsonl` (розв'язки Qwen3, відфільтровані за відповіддю), `sft_fit_synth.jsonl`, `synth.jsonl`, `shots.jsonl`. Сирі `train.csv`, `test.csv`, `sample_submission.csv` не включені (див. нижче) |
| `runs/` | результати прогонів на val і test (`val_*.jsonl`, `summary.md`), нотатки `NOTES.md`, файли адаптера (ваги `*.safetensors` лише на Hugging Face) |
| `colab/` | допоміжна черга завдань для Colab-воркерів |
| `tests/` | `pytest` |
| `RUNBOOK.md` | повний порядок запуску етапів E0–E5 |

## Як відтворити

1. Завантажити дані змагання з Kaggle (Ukrainian School Math SLM, HW4) і покласти `train.csv`, `test.csv`, `sample_submission.csv` у `data/`.
2. GPU T4 (16 ГБ). Моделі йдуть у 4-bit через `transformers`; залежності для навчання й вчителя — у `requirements-gpu.txt`. Для Gemma потрібно прийняти ліцензії `google/gemma-3-4b-it` і `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` на Hugging Face.
3. Основні команди (`G` = `google/gemma-3-4b-it`, `M` = `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`):

```
# промптинг на val (стратегії: direct, cot, pot, fewshot)
python -m hw4.infer --model $M --strategy cot --split val --out runs/val_m_cot.jsonl
python -m hw4.evaluate runs/val_*.jsonl --errors 3 > runs/summary.md

# LoRA SFT на розв'язках вчителя
python -m hw4.train_sft --base $M --data data/sft_fit.jsonl --out runs/lora_m_fit --merged /content/models/m_fit
python -m hw4.infer --model /content/models/m_fit --strategy cot --split val --out runs/val_ft_m_fit.jsonl

# test і файл для Kaggle
python -m hw4.infer --model /content/models/m_fit --strategy cot --split test --shard 0/8 --out runs/test_ft_m_fit_0.jsonl   # і 1/8 … 7/8
python -m hw4.make_submission runs/test_ft_m_fit_*.jsonl --out submission.csv
```

Відновити змерджені ваги з адаптера: `python -m hw4.merge_lora --adapter runs/lora_m_fit --out /content/models/m_fit`.
Тести: `python -m pytest -q`.
Детальніше про етапи, вчителя Qwen3 і Colab-воркери — у `RUNBOOK.md`.
