import json, urllib.request, time, subprocess

HOST = "http://localhost:8080/v1/chat/completions"
TPR = 12

def nvidia_mem():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10
    )
    parts = r.stdout.strip().replace(" MiB", "").split(", ")
    return int(parts[0]), int(parts[1])

def send_prompt(filler_tokens, label=""):
    chunk = "The history of computing is a fascinating journey through human innovation. "
    repeats = max(0, filler_tokens // TPR)
    prompt = (chunk * repeats) + " What was the most important? Just answer."
    data = json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":5,"temperature":0}).encode()
    req = urllib.request.Request(HOST, data=data, headers={"Content-Type":"application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    t = resp.get("timings", {})
    pt = resp.get("usage", {}).get("prompt_tokens", 0)
    return {"pt": pt, "gs": t.get("predicted_per_second", 0), "ps": t.get("prompt_per_second", 0)}

print("=== KV Cache Memory Growth (Single Continuous Session) ===", flush=True)
print("Model: Qwen 3.6-35B-A3B MoE IQ4_NL | 1x RTX 3090", flush=True)
print("KV: K=q8_0, V=turbo3 | Spec: MTP | --cache-reuse 256", flush=True)
print("Context: 163,840 tokens", flush=True)
print(flush=True)

# Baseline
used_before, total = nvidia_mem()
print(f"BASELINE (idle):   {used_before} MiB / {total} MiB used", flush=True)

print("Warming up...", flush=True)
send_prompt(0, "warmup")
print(flush=True)

for target in [0, 20000, 40000, 60000, 80000, 100000, 120000, 140000, 160000]:
    used_before, total = nvidia_mem()
    try:
        r = send_prompt(target, f"{target//1000}K")
        used_after, total = nvidia_mem()
        delta = used_after - used_before
        print(f"  Fill={r['pt']:>6} tok | Gen={r['gs']:4.0f} t/s | Prompt={r['ps']:4.0f} t/s | VRAM: {used_before} -> {used_after} MiB (+{delta:>4} MiB)", flush=True)
    except Exception as e:
        used_after, total = nvidia_mem()
        delta = used_after - used_before
        print(f"  Fill={target:>6} tok | FAILED: {str(e)[:80]} | VRAM delta: +{delta} MiB", flush=True)
        break

used_final, total = nvidia_mem()
base_vram = 20232  # from baseline measurement
print(flush=True)
print(f"Final VRAM: {used_final} MiB / {total} MiB", flush=True)
print(f"Total growth from idle: +{used_final - base_vram} MiB", flush=True)
print(f"That means ~{(used_final - base_vram) / 160:.1f} MiB/Ktok KV cache cost", flush=True)
print(flush=True)
print("Done.", flush=True)
