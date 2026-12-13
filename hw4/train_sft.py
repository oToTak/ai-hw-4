"""LoRA SFT (Unsloth) на верифікованих розв'язках. Приклад:

python -m hw4.train_sft --base google/gemma-3-4b-it --data data/sft.jsonl --out runs/lora_gemma --merged runs/merged_gemma
Навчання йде лише на fit-частині train (+ синтетика); val не потрапляє у дані (перевіряється нижче).
"""
import argparse

from .common import load_jsonl, load_train, split_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged", help="куди зберегти змерджені fp16 ваги")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--push_to", help="HF repo id для публікації змерджених ваг")
    args = ap.parse_args()

    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    _, val = split_train(load_train())
    val_ids = {r["id"] for r in val}
    rows = [x for p in args.data for x in load_jsonl(p)]
    assert not any(x["id"] in val_ids for x in rows), "ВИТІК: val-задача у тренувальних даних"
    print(f"train examples: {len(rows)}")

    model, tok = FastModel.from_pretrained(args.base, max_seq_length=args.max_len,
                                           load_in_4bit=True, full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=args.r, lora_alpha=args.r, lora_dropout=0, bias="none",
                                     random_state=0)
    texts = [tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
             for x in rows]
    ds = Dataset.from_dict({"text": texts}).shuffle(seed=0)
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs, learning_rate=args.lr,
        warmup_ratio=0.05, lr_scheduler_type="cosine", logging_steps=10, optim="adamw_8bit",
        weight_decay=0.01, seed=0, report_to="none", output_dir=args.out, save_strategy="no",
        fp16=True, bf16=False, max_length=args.max_len))
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    trainer.train()
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    if args.merged:
        model.save_pretrained_merged(args.merged, tok, save_method="merged_16bit")
    if args.push_to:
        model.push_to_hub_merged(args.push_to, tok, save_method="merged_16bit")


if __name__ == "__main__":
    main()
