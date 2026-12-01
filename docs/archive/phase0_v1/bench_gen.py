"""vLLM batched throughput + greedy baseline. Runs in the vLLM container."""
import argparse
import json
import subprocess
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--rev")
p.add_argument("--tasks", required=True)
p.add_argument("--out", required=True)
p.add_argument("--lora")
p.add_argument("--k", type=int, default=8)
p.add_argument("--max-num-seqs", type=int, default=128)
p.add_argument("--util", type=float, default=0.72)
a = p.parse_args()


def used():
    q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(q).split()[0])


def main():
    base, peak, stop = used(), [0], threading.Event()

    def poll():
        while not stop.wait(0.25):
            peak[0] = max(peak[0], used())

    threading.Thread(target=poll, daemon=True).start()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    t0 = time.time()
    llm = LLM(model=a.model, revision=a.rev, max_model_len=4096, gpu_memory_utilization=a.util,
              max_num_seqs=a.max_num_seqs, seed=0, enable_lora=bool(a.lora), max_lora_rank=16)
    load = time.time() - t0
    lora = LoRARequest("dry", 1, a.lora) if a.lora else None
    tasks = [json.loads(x) for x in open(a.tasks)]
    msgs = [[{"role": "user", "content": t["prompt"]}] for t in tasks]
    llm.chat(msgs[:4], SamplingParams(max_tokens=32), lora_request=lora, use_tqdm=False)  # warm-up
    res = {}
    runs = (("sampled", SamplingParams(n=a.k, temperature=0.8, top_p=0.95, max_tokens=1024, seed=0)),
            ("greedy", SamplingParams(temperature=0, max_tokens=1024)))
    for name, sp in runs:
        t = time.time()
        outs = llm.chat(msgs, sp, lora_request=lora, use_tqdm=False)
        dt = time.time() - t
        comps = [c for o in outs for c in o.outputs]
        tok = sum(len(c.token_ids) for c in comps)
        res[name] = {"seconds": round(dt, 1), "attempts": len(comps), "out_tokens": tok,
                     "tok_s": round(tok / dt), "attempts_s": round(len(comps) / dt, 2),
                     "mean_out": round(tok / len(comps), 1),
                     "mean_in": round(sum(len(o.prompt_token_ids) for o in outs) / len(outs), 1),
                     "truncated": sum(c.finish_reason == "length" for c in comps)}
        with open(f"{a.out}.{name}.jsonl", "w") as f:
            for task, o in zip(tasks, outs):
                f.write(json.dumps({"id": task["id"], "texts": [c.text for c in o.outputs]}) + "\n")
    stop.set()
    res.update(model=a.model, lora=a.lora, load_s=round(load, 1), vram_before_mib=base, vram_peak_mib=peak[0])
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
