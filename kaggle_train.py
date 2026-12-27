# مسلم — تدريب LoRA + تصدير GGUF (خلية واحدة، Kaggle T4)
import os, subprocess, sys, json, glob, time
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
print("GPU:", subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip())
subprocess.run([sys.executable,"-m","pip","install","-q","-U","transformers","peft","trl","datasets","accelerate"],check=True)
import shutil
shutil.rmtree("/kaggle/working/mdata", ignore_errors=True)
r=subprocess.run(["git","clone","--depth","1","https://github.com/VKeyboard/muslim-training-data","/kaggle/working/mdata"],capture_output=True,text=True)
print("clone rc:",r.returncode, (r.stderr or "")[-200:])
print("files:",os.listdir("/kaggle/working/mdata")[:8])
DATA="/kaggle/working/mdata/stage1_quran.jsonl"
LIMIT=int(os.environ.get("LIMIT","5000"))
rows=[]
with open(DATA,encoding="utf-8") as f:
    for line in f:
        line=line.strip()
        if line: rows.append(json.loads(line))
        if len(rows)>=LIMIT: break
print("examples:",len(rows))
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
BASE="Qwen/Qwen3-0.6B"
tok=AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def render(ex):
    try: t=tok.apply_chat_template(ex["messages"],tokenize=False)
    except Exception: t="".join(f"<|{m['role']}|>\n{m['content']}\n" for m in ex["messages"])
    return {"text":t}
ds=Dataset.from_list([render(x) for x in rows])
BF16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
print("bf16:",BF16)
m=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.bfloat16 if BF16 else torch.float16)
m.config.use_cache=False
cfg=LoraConfig(r=32,lora_alpha=64,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
m=get_peft_model(m,cfg); m.print_trainable_parameters()
args=SFTConfig(output_dir="/kaggle/working/adapter",num_train_epochs=1,per_device_train_batch_size=4,
    gradient_accumulation_steps=4,learning_rate=1e-4,lr_scheduler_type="cosine",warmup_steps=20,
    logging_steps=25,save_strategy="no",max_length=1024,dataset_text_field="text",
    bf16=BF16,fp16=not BF16,report_to=[])
t0=time.time()
import traceback
try:
    SFTTrainer(model=m,args=args,train_dataset=ds,processing_class=tok).train()
except Exception:
    print("TRAIN_FAILED"); traceback.print_exc(); raise SystemExit(1)
print(f"train_seconds={time.time()-t0:.0f}")
m.save_pretrained("/kaggle/working/adapter"); tok.save_pretrained("/kaggle/working/adapter")
merged=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16)
from peft import PeftModel
merged=PeftModel.from_pretrained(merged,"/kaggle/working/adapter").merge_and_unload()
merged.save_pretrained("/kaggle/working/merged"); tok.save_pretrained("/kaggle/working/merged")
subprocess.run(["git","clone","--depth","1","https://github.com/ggml-org/llama.cpp","/kaggle/working/llama.cpp"],check=True)
subprocess.run([sys.executable,"/kaggle/working/llama.cpp/convert_hf_to_gguf.py","/kaggle/working/merged","--outfile","/kaggle/working/muslim-f16.gguf","--outtype","f16"],check=True)
print("F16:",os.path.getsize("/kaggle/working/muslim-f16.gguf"))
subprocess.run(["cmake","-S","/kaggle/working/llama.cpp","-B","/kaggle/working/llama.cpp/build","-DGGML_NATIVE=OFF"],check=True)
subprocess.run(["cmake","--build","/kaggle/working/llama.cpp/build","-j","--target","llama-quantize"],check=True)
for q in ["Q6_K","Q8_0"]:
    out=f"/kaggle/working/muslim-{q}.gguf"
    subprocess.run(["/kaggle/working/llama.cpp/build/bin/llama-quantize","/kaggle/working/muslim-f16.gguf",out,q],check=True)
    print(q, os.path.getsize(out))
print("DONE")
