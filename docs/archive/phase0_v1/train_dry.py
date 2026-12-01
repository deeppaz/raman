"""Dry-run QLoRA steps on synthetic text (no benchmark data). Runs in the Unsloth container."""
import argparse
import json
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--model", default="unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit")
p.add_argument("--rev")
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--steps", type=int, default=15)
p.add_argument("--save")
p.add_argument("--out", required=True)
a = p.parse_args()

from unsloth import FastLanguageModel  # must be imported before trl/transformers
import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer


def used():
    q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(q).split()[0])


base = used()
model, tok = FastLanguageModel.from_pretrained(a.model, revision=a.rev, max_seq_length=a.seq, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth")

# Every row overflows seq, so each batch is worst-case (bs x seq, no padding).
body = "".join(f"def f{j}(x):\n    return x + {j}\n\n" for j in range(400))
ds = Dataset.from_dict({"text": [f"# row {i}\n" + body for i in range(a.bs * a.steps)]})
times, smi = [], [0]


class Cb(TrainerCallback):
    def on_step_begin(self, *_, **__):
        torch.cuda.synchronize()
        self.t = time.time()

    def on_step_end(self, *_, **__):
        torch.cuda.synchronize()
        times.append(time.time() - self.t)
        smi[0] = max(smi[0], used())


tr = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, callbacks=[Cb()], args=SFTConfig(
    output_dir="/tmp/o", per_device_train_batch_size=a.bs, max_steps=a.steps, learning_rate=1e-5,
    logging_steps=5, optim="adamw_8bit", seed=0, report_to="none", dataset_text_field="text",
    max_length=a.seq, packing=False, save_strategy="no"))
torch.cuda.reset_peak_memory_stats()
st = tr.train()
s = sorted(times[3:])
med = s[len(s) // 2]
res = {"model": a.model, "seq": a.seq, "bs": a.bs, "steps": len(times), "median_step_s": round(med, 3),
       "train_tok_s": round(a.seq * a.bs / med), "peak_alloc_mib": torch.cuda.max_memory_allocated() >> 20,
       "peak_reserved_mib": torch.cuda.max_memory_reserved() >> 20, "smi_before_mib": base,
       "smi_peak_mib": smi[0], "loss": round(st.training_loss, 3)}
if a.save:
    model.save_pretrained(a.save)
    tok.save_pretrained(a.save)
json.dump(res, open(a.out, "w"), indent=1)
print("RESULT", json.dumps(res))
