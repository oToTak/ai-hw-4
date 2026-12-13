"""Відновити змерджені fp16 ваги з LoRA-адаптера (тим самим шляхом, що й наприкінці train_sft).

python -m hw4.merge_lora --adapter runs/lora_m_fit --out /content/models/m_fit
Якщо --out уже є, нічого не робить.
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        print(f"{out} уже є")
        return

    from unsloth import FastModel

    model, tok = FastModel.from_pretrained(args.adapter, max_seq_length=1536, load_in_4bit=True,
                                           full_finetuning=False)
    tmp = out.with_name(out.name + ".tmp")  # обірваний мердж не має виглядати готовим
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained_merged(str(tmp), tok, save_method="merged_16bit")
    tmp.rename(out)
    print(f"merged -> {out}")


if __name__ == "__main__":
    main()
