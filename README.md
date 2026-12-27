# بيانات تدريب «مسلم»

نصوص المصادر الدينية بصيغة JSONL للمحادثة:
- `stage1_quran.jsonl` — 6236 مثال (الآية + التفسير الميسر)
- `stage2_hadith.jsonl` — 36,064 مثال (نسبة الحديث لكتابه ورقمه ودرجته)
- `stage3_style.jsonl` — أمثلة أسلوب ورفض

الاستخدام على Colab:
    !git clone https://github.com/VKeyboard/muslim-training-data
    %cd muslim-training-data
    !pip install -q -U transformers peft trl datasets accelerate
    !python train_lora.py --stage 1 --base Qwen/Qwen3-0.6B --out ./adapter_s1 --epochs 1 --limit 5000
