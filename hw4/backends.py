"""Два бекенди генерації; обидва приймають список чатів і повертають список списків відповідей.

hf   — transformers + bitsandbytes: Gemma 3 / MamayLM на T4. vLLM не запускає Gemma 3 у float16, bfloat16 на T4 нема,
       тому ваги квантуються (4bit/8bit), а обчислення йдуть у float32.
vllm — для вчителя Qwen3 (float16 працює, значно швидше).
"""
import os
import time


def generate_vllm(model_name, convs, n, temperature, max_tokens, max_len, no_think):
    from vllm import LLM, SamplingParams

    llm = LLM(model_name, dtype="float16", max_model_len=max_len, gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                        max_tokens=max_tokens, n=n)
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if no_think else {}
    return [[c.text for c in o.outputs] for o in llm.chat(convs, sp, use_tqdm=True, **kw)]


def generate_hf(model_name, convs, n, temperature, max_tokens, quant, batch_size):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # менше фрагментації на T4
    import torch
    from transformers import (AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, set_seed)

    set_seed(0)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if quant == "4bit":
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=True)
    else:
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(model_name, quantization_config=qcfg,
                                                        dtype=torch.float32, device_map={"": 0}).eval()
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)  # менше паддингу
    step = max(1, batch_size // n)
    sample = {"do_sample": True, "temperature": temperature, "top_p": 0.95} if temperature > 0 else {"do_sample": False}
    out, started = [None] * len(texts), time.time()
    start = 0
    while start < len(order):
        idx = order[start:start + step]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        try:
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_tokens, num_return_sequences=n,
                                     pad_token_id=tok.pad_token_id, **sample)
        except torch.cuda.OutOfMemoryError:
            if step == 1:
                raise
            step = max(1, step // 2)
            torch.cuda.empty_cache()
            print(f"OOM -> батч {step}", flush=True)
            continue
        new = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, i in enumerate(idx):
            out[i] = new[k * n:(k + 1) * n]
        start += len(idx)
        print(f"{start}/{len(order)} задач, {time.time() - started:.0f} с", flush=True)
    return out
