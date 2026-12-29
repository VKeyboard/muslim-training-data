# -*- coding: utf-8 -*-
"""تصدير الموديل على CPU: دمج الـadapter + GGUF + Q6_K + رفع. مش محتاج GPU."""
import os, subprocess, sys, json, urllib.request, zipfile, time
t0=time.time()
print("CPU export start", flush=True)
subprocess.run([sys.executable,"-m","pip","install","-q","-U","transformers","peft","safetensors"],check=True)
os.makedirs("/kaggle/working",exist_ok=True)
REPO="ahmedalking-tts/muslim-qwen3-06b"; TOK=os.environ.get("HF_TOKEN","")
open("/kaggle/working/hf.txt","w").write(TOK)
def dl(name,dest):
    rq=urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/{name}",headers={"Authorization":"Bearer "+TOK})
    open(dest,"wb").write(urllib.request.urlopen(rq,timeout=600).read())
    print("downloaded",name,os.path.getsize(dest),flush=True)
try:
    dl("ckpt.zip","/kaggle/working/adapter1.zip"); print("source: ckpt.zip",flush=True)
except Exception as e:
    print("ckpt.zip missing, using adapter1.zip",e,flush=True); dl("adapter1.zip","/kaggle/working/adapter1.zip")
with zipfile.ZipFile("/kaggle/working/adapter1.zip") as z: z.extractall("/kaggle/working")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
print("loading base",flush=True)
base=AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",torch_dtype=torch.float32)
tok=AutoTokenizer.from_pretrained("/kaggle/working/adapter")
print("merging",flush=True)
m=PeftModel.from_pretrained(base,"/kaggle/working/adapter").merge_and_unload()
m.save_pretrained("/kaggle/working/merged"); tok.save_pretrained("/kaggle/working/merged")
del m, base
print("merged",flush=True)
subprocess.run(["git","clone","--depth","1","https://github.com/ggml-org/llama.cpp","/kaggle/working/llama.cpp"],check=True)
subprocess.run([sys.executable,"/kaggle/working/llama.cpp/convert_hf_to_gguf.py","/kaggle/working/merged","--outfile","/kaggle/working/muslim-f16.gguf","--outtype","f16"],check=True)
print("F16",os.path.getsize("/kaggle/working/muslim-f16.gguf"),flush=True)
subprocess.run(["bash","-lc","cd /kaggle/working && curl -sL -o ll.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13753/llama-b13753-bin-ubuntu-x64.tar.gz && tar xzf ll.tar.gz"],check=True)
sizes={"f16":os.path.getsize("/kaggle/working/muslim-f16.gguf")}
for q in ["Q6_K"]:
    out=f"/kaggle/working/muslim-{q}.gguf"
    subprocess.run(["/kaggle/working/llama-b13753/llama-quantize","/kaggle/working/muslim-f16.gguf",out,q],check=True)
    sizes[q]=os.path.getsize(out); print(q,sizes[q],flush=True)
print("SIZES",json.dumps(sizes),flush=True)
subprocess.run(["bash","-lc",f"cd /kaggle/working && HF_TOKEN=$(cat hf.txt) hf upload {REPO} muslim-Q6_K.gguf m-q6k-1300.gguf --private"],check=False)
print("UPLOADED m-q6k-full.gguf",flush=True)
print("DONE",flush=True)
