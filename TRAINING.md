# خطة تدريب «مسلم» — موديل ٦٠٠ ميجا على مراحل

## الحجم: الأرقام الحقيقية
| القاعدة | التكميم | الحجم النهائي |
|---|---|---|
| Qwen3-0.6B | Q8_0 | ≈ 640 ميجا |
| **Qwen3-0.6B** | **Q6_K** | **≈ 500 ميجا** ✅ |
| Qwen3-0.6B | Q4_K_M | ≈ 400 ميجا |
| Qwen2.5-0.5B-Instruct | Q8_0 | ≈ 530 ميجا |
| Qwen2.5-1.5B-Instruct | Q4_K_M | ≈ 1.0 جيجا ❌ |
| Qwen2.5-1.5B-Instruct | Q2_K | ≈ 600 ميجا (جودة عربي ضعيفة) |

**القرار:** Qwen3-0.6B + LoRA + Q6_K ≈ ٥٠٠ ميجا. معاه في نفس التطبيق قاعدة المصادر (٣٥ ميجا مضغوطة)،
فالمجموع ≈ ٥٣٥ ميجا، والنموذج بيقرأ من المصادر ويستشهد منها بدل ما يحفظها في أوزانه.

## المراحل
- **م١ — القرآن والتفسير:** 6236 مثال (`data/stage1_quran.jsonl`). الهدف: يربط الآية بتفسيرها الميسر.
- **م٢ — الأحاديث ونسبتها:** 36,064 مثال (`data/stage2_hadith.jsonl`). الهدف: يعرف الكتاب ورقم الحديث ودرجته.
- **م٣ — أسئلة طبيعية:** `generate_qa.py` بيولّد أسئلة من مقاطع حقيقية + أمثلة رفض (`stage3_style.jsonl`).
- **م٤ — ما بعد التدريب:** تقييم على ١٠٠ سؤال، وكل إجابة تتقارن بالدليل من قاعدة البيانات.

## خطوات التشغيل (Colab / Kaggle — T4 مجاني)
```bash
pip install -q transformers peft trl datasets accelerate bitsandbytes
python train_lora.py --stage 1 --base Qwen/Qwen3-0.6B --out ./adapter_s1 --epochs 1
python train_lora.py --stage 2 --base Qwen/Qwen3-0.6B --out ./adapter_s2 --resume ./adapter_s1 --epochs 1
# دمج الـadapter مع القاعدة
python -c "from peft import PeftModel;from transformers import AutoModelForCausalLM,AutoTokenizer;\
m=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B');m=PeftModel.from_pretrained(m,'./adapter_s2');m=m.merge_and_unload();\
m.save_pretrained('./merged');AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B').save_pretrained('./merged')"
bash export_gguf.sh ./merged ./muslim-qwen3-0.6b Q6_K
```

## الوقت المتوقع على T4
- تجربة ٥٠٠٠ مثال (epoch واحد): ٨–١٢ دقيقة.
- م١ كاملة (6236، سياق 1024): ٢٥–٤٠ دقيقة.
- م٢ كاملة (36,064): ١.٥–٢.٥ ساعة.
- التصدير والتكميم: ١٠–٢٠ دقيقة.

## قواعد ثابتة
- الاستشهاد في التطبيق والبوت بيتكتب من قاعدة البيانات، مش من الموديل — حتى لو الموديل غلط.
- أي سؤال مالوش مقطع مطابق: «مش لاقي دليل»، مش إجابة من الذاكرة.

## نتائج مقاسة فعليًا (2026-12-27، Colab T4)
- تجربة 3000 مثال (المرحلة ١): 187 تحديث، **585 ثانية**، الخسارة 1.879 → 0.868.
- GGUF f16: **1,198,182,240** بايت.
- Q6_K: **495,112,768** بايت (472 MiB) ✅ يحقق شرط ≤600 ميجا.
- Q8_0: **639,452,736** بايت (610 MiB).
- الملف مرفوع على ريبو خاص: https://huggingface.co/ahmedalking-tts/muslim-qwen3-06b

### ملاحظات تشغيلية مهمة
- كارت T4 **لا يدعم bf16** — لازم fp16، وإلا التدريب يفشل في backward.
- `SFTConfig` في نسخ TRL الحديثة ما بتقبلش `warmup_ratio` (استخدم `warmup_steps`)، ومسار `chunked_logprob` بيستخدم bf16 داخليًا — لذلك استخدمنا حلقة PyTorch مباشرة بدل TRL.
- بناء `llama-quantize` لازم يتم كهدف منفصل: `cmake --build build -j --target llama-quantize`.
- Kaggle GPU موقوف على الحساب لحد التحقق من رقم الموبايل؛ Colab T4 شغّال.
