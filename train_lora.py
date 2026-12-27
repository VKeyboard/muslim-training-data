#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LoRA تدريب على مراحل — يشتغل على كارت مجاني (Colab T4 16GB) أو على CPU ببطء.
الاستخدام:  python train_lora.py --stage 1 --base Qwen/Qwen3-0.6B --out ./adapter_s1
"""
import argparse, json, os, glob

def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="1")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="./adapter")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel
    from trl import SFTTrainer, SFTConfig

    files = sorted(glob.glob(f"data/stage{a.stage}_*.jsonl"))
    if not files:
        raise SystemExit("مفيش ملفات بيانات للمرحلة " + a.stage)
    ds = load(files)
    if a.limit:
        ds = ds[:a.limit]
    print(f"stage {a.stage}: {len(ds)} مثال من {files}")

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def render(ex):
        msgs = ex["messages"]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            text = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in msgs)
        return {"text": text}

    from datasets import Dataset
    ds = Dataset.from_list([render(x) for x in ds])

    kw = dict(torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    model.config.use_cache = False
    if a.resume:
        model = PeftModel.from_pretrained(model, a.resume, is_trainable=True)
    else:
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
                     gradient_accumulation_steps=a.accum, learning_rate=a.lr, lr_scheduler_type="cosine",
                     warmup_ratio=0.03, logging_steps=20, save_strategy="epoch", max_length=a.maxlen,
                     dataset_text_field="text", bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
                     report_to=[])
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print("تم حفظ الـadapter في", a.out)

if __name__ == "__main__":
    main()
