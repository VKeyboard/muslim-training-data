import os, subprocess, sys, json, glob, time, urllib.request, shutil
import torch
print("GPU:", subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip(), flush=True)
subprocess.run([sys.executable,"-m","pip","install","-q","-U","transformers","peft","datasets","accelerate"],check=True)
shutil.rmtree("/kaggle/working/mdata", ignore_errors=True)
r=subprocess.run(["git","clone","--depth","1","https://github.com/VKeyboard/muslim-training-data","/kaggle/working/mdata"],capture_output=True,text=True)
print("clone rc:",r.returncode,flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
BASE="Qwen/Qwen3-0.6B"; MAXLEN=640; BS=2; ACC=8; LR=8e-5; EPOCHS=1
START=2500       # إكمال من ckpt 1200
STEPS_MAX=99999  # يكمل لآخر البيانات ثم يصدّر
REPO="ahmedalking-tts/muslim-qwen3-06b"
if os.environ.get("HF_TOKEN"):
    open("/kaggle/working/hf.txt","w").write(os.environ["HF_TOKEN"].strip())
ADAPTER_ZIP="ckpt.zip"
rows=[]
import glob as _g
for p in sorted(_g.glob("/kaggle/working/mdata/stage*.jsonl")):
    with open(p,encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line: rows.append(json.loads(line))
print("total rows:",len(rows),flush=True)
print("examples:",len(rows),flush=True)
tok=AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def enc(ex):
    try: t=tok.apply_chat_template(ex["messages"],tokenize=False)
    except Exception: t="".join(f"<|{m['role']}|>\n{m['content']}\n" for m in ex["messages"])
    return tok(t,truncation=True,max_length=MAXLEN,padding=False)["input_ids"]
data=[x for x in (enc(e) for e in rows) if len(x)>8]
print("encoded:",len(data),flush=True)
FP16=torch.cuda.is_available()
model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16 if FP16 else torch.float32)
if FP16: model=model.cuda()
model.gradient_checkpointing_enable()
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
model.print_trainable_parameters()
if START>0:
    import zipfile
    url=f"https://huggingface.co/{REPO}/resolve/main/{ADAPTER_ZIP}"
    print("resume from",url,flush=True)
    def _dl(name):
        u=f"https://huggingface.co/{REPO}/resolve/main/{name}"
        rq=urllib.request.Request(u, headers={"Authorization":"Bearer "+os.environ.get("HF_TOKEN","")})
        return urllib.request.urlopen(rq,timeout=300).read()
    try:
        open("/kaggle/working/ckpt.zip","wb").write(_dl("ckpt.zip"))
        print("resume source: ckpt.zip",flush=True)
    except Exception as e:
        print("ckpt.zip missing, fallback adapter1.zip",e,flush=True)
        open("/kaggle/working/ckpt.zip","wb").write(_dl("adapter1.zip"))
    with zipfile.ZipFile("/kaggle/working/ckpt.zip") as z: z.extractall("/kaggle/working")
    import safetensors.torch as _st
    from peft import set_peft_model_state_dict
    sd=_st.load_file("/kaggle/working/adapter/adapter_model.safetensors")
    set_peft_model_state_dict(model,sd)
    print("resumed ok",flush=True)
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR)
scaler=torch.amp.GradScaler("cuda",enabled=FP16)
import random
random.seed(0); random.shuffle(data)
t0=time.time(); step=0; losses=[]
model.train()
for epoch in range(EPOCHS):
    for i in range(0,len(data)-BS,BS):
        chunk=[data[j] for j in range(i,i+BS)]
        mx=max(len(c) for c in chunk)
        ids=torch.tensor([c+[tok.pad_token_id]*(mx-len(c)) for c in chunk],device="cuda" if FP16 else "cpu")
        am=(ids!=tok.pad_token_id).long()
        with torch.autocast("cuda",dtype=torch.float16,enabled=FP16):
            out=model(input_ids=ids,attention_mask=am,labels=ids)
            loss=out.loss/ACC
        scaler.scale(loss).backward()
        losses.append(float(out.loss))
        if (i//BS+1)%ACC==0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step+=1
            if step%25==0: print(f"step {step} loss {sum(losses[-25:])/len(losses[-25:]):.4f} {time.time()-t0:.0f}s",flush=True)
            if step%200==0:
                try:
                    model.save_pretrained("/kaggle/working/adapter"); tok.save_pretrained("/kaggle/working/adapter")
                    open("/kaggle/working/ckpt_step.txt","w").write(str(step))
                    subprocess.run(["bash","-lc","cd /kaggle/working && rm -f ckpt.zip && zip -qr ckpt.zip adapter"],check=True)
                    subprocess.run(["bash","-lc","cd /kaggle/working && HF_TOKEN=$(cat hf.txt) hf upload "+REPO+" ckpt.zip ckpt.zip --private && HF_TOKEN=$(cat hf.txt) hf upload "+REPO+" ckpt_step.txt ckpt_step.txt --private"],check=False)
                    print(f"CKPT_SAVED {step}",flush=True)
                except Exception as e: print("ckpt fail",e,flush=True)
            if step>=STEPS_MAX: break
    if step>=STEPS_MAX: break
print(f"train_seconds={time.time()-t0:.0f} steps={step}",flush=True)
model.save_pretrained("/kaggle/working/adapter"); tok.save_pretrained("/kaggle/working/adapter")
print(f"CHECKPOINT steps={step} secs={time.time()-t0:.0f}",flush=True)
try:
    subprocess.run(["bash","-lc","cd /kaggle/working && zip -qr adapter_save.zip adapter"],check=True)
    subprocess.run(["bash","-lc",f"cd /kaggle/working && HF_TOKEN=$(cat /kaggle/working/hf.txt) hf upload {REPO} adapter_save.zip {ADAPTER_ZIP} --private"],check=False)
    print("adapter uploaded",flush=True)
except Exception as e: print("adapter upload failed",e,flush=True)
if step>=STEPS_MAX:
    print("PHASE_STOP",step,flush=True); sys.exit(0)
del model
base=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16)
merged=PeftModel.from_pretrained(base,"/kaggle/working/adapter").merge_and_unload()
merged.save_pretrained("/kaggle/working/merged"); tok.save_pretrained("/kaggle/working/merged")
del merged, base
subprocess.run(["git","clone","--depth","1","https://github.com/ggml-org/llama.cpp","/kaggle/working/llama.cpp"],check=True)
subprocess.run([sys.executable,"/kaggle/working/llama.cpp/convert_hf_to_gguf.py","/kaggle/working/merged","--outfile","/kaggle/working/muslim-f16.gguf","--outtype","f16"],check=True)
print("F16",os.path.getsize("/kaggle/working/muslim-f16.gguf"),flush=True)
subprocess.run(["cmake","-S","/kaggle/working/llama.cpp","-B","/kaggle/working/llama.cpp/build","-DGGML_NATIVE=OFF"],check=True)
subprocess.run(["cmake","--build","/kaggle/working/llama.cpp/build","-j","--target","llama-quantize"],check=True)
sizes={"f16":os.path.getsize("/kaggle/working/muslim-f16.gguf"),"train_seconds":int(time.time()-t0),"steps":step,"examples":len(data)}
for q in ["Q6_K","Q8_0"]:
    out=f"/kaggle/working/muslim-{q}.gguf"
    subprocess.run(["/kaggle/working/llama.cpp/build/bin/llama-quantize","/kaggle/working/muslim-f16.gguf",out,q],check=True)
    sizes[q]=os.path.getsize(out); print(q,sizes[q],flush=True)
print("SIZES",json.dumps(sizes),flush=True)
try:
    print("sizes",sizes,flush=True)
    req=urllib.request.Request("https://muslim-bot.ahmedalking-xxxx00pr.workers.dev/tg/muslim-d9d76a646749/note",
        data=json.dumps({"text":json.dumps(sizes)}).encode(),
        headers={"content-type":"application/json","x-seed":"muslim-d9d76a646749"})
    print(urllib.request.urlopen(req,timeout=30).read().decode()[:80],flush=True)
except Exception as e:
    print("note failed",e,flush=True)
print("DONE",flush=True)
