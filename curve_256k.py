import json, urllib.request, time

HOST = "http://localhost:8080/v1/chat/completions"

def test(prompt, mt=10, label=""):
    data = json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":mt,"temperature":0}).encode()
    req = urllib.request.Request(HOST, data=data, headers={"Content-Type":"application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
        t = resp.get("timings", {})
        pt = resp.get("usage", {}).get("prompt_tokens", 0)
        gs = t.get("predicted_per_second", 0)
        gtok = t.get("predicted_n", 0)
        ps = t.get("prompt_per_second", 0)
        v = resp.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"  {label}: fill={pt} tok | gen={gtok}tok @ {gs:.0f} t/s | prompt={ps:.0f} t/s | cached={v}", flush=True)
        return {"pt": pt, "gs": gs}
    except Exception as e:
        print(f"  {label}: {str(e)[:80]}", flush=True)
        return None

print("=== Speed curve at 256K context (q8_0 K / turbo3 V) ===", flush=True)
print(f"  Build: AtomicBot TurboQuant, --cache-reuse 256", flush=True)
print(f"  Model: Qwen3.6-35B-A3B MoE IQ4_NL", flush=True)
print(f"  GPU: RTX 3090 (24 GB), 16 CPU cores", flush=True)
print(flush=True)

chunk = "The history of computing is a fascinating journey through human innovation. "
TPR = 12  # tokens per repeat

for label, target in [
    ("empty", 0),
    ("20K", 20000),
    ("40K", 40000),
    ("60K", 60000),
    ("80K", 80000),
    ("96K", 96000),
    ("110K", 110000),
    ("128K", 128000),
    ("160K", 160000),
    ("192K", 192000),
    ("224K", 224000),
    ("256K", 256000),
]:
    if target == 0:
        test("What is 7 * 13? Just the number.", 10, label)
    else:
        repeats = target // TPR
        filler = chunk * repeats
        test(filler + " What was the most important invention? Just the answer.", 10, label)

print()
print("Done.", flush=True)
