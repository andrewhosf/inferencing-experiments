import json, urllib.request, time, subprocess

HOST = "http://localhost:8080/v1/chat/completions"

def nvidia_mem():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10
    )
    parts = r.stdout.strip().replace(" MiB", "").split(", ")
    return int(parts[0]), int(parts[1])

def send_prompt(size, label=""):
    chunk = "The history of computing is a fascinating journey through human innovation. "
    repeats = size // 12
    prompt = (chunk * repeats) + " Briefly explain."
    data = json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":3,"temperature":0}).encode()
    req = urllib.request.Request(HOST, data=data, headers={"Content-Type":"application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    t = resp.get("timings", {})
    pt = resp.get("usage", {}).get("prompt_tokens", 0)
    return {"pt": pt, "gs": t.get("predicted_per_second", 0), "ps": t.get("prompt_per_second", 0)}

print("=== VRAM trace: tail end (120K -> 160K) ===", flush=True)
print(flush=True)

# Check current state first
used_before, total = nvidia_mem()
print(f"Current VRAM: {used_before} MiB / {total} MiB", flush=True)
print(flush=True)

# The KV is already cached from the previous run, so cache_reuse should help
for target in [120000, 130000, 140000, 150000, 160000]:
    used_before, total = nvidia_mem()
    try:
        r = send_prompt(target, f"{target//1000}K")
        used_after, total = nvidia_mem()
        delta = used_after - used_before
        # Checkpoints at 8192 intervals
        ckpt = 122880  # 15 * 8192
        print(f"  Fill={r['pt']:>6} tok | Gen={r['gs']:4.0f} t/s | P={r['ps']:4.0f} t/s | VRAM: {used_before} -> {used_after} (+{delta:>4}) MiB", flush=True)
    except Exception as e:
        used_after, total = nvidia_mem()
        delta = used_after - used_before
        print(f"  {target//1000}K: FAILED: {str(e)[:80]} | VRAM now {used_after} MiB", flush=True)
        break

used_final, total = nvidia_mem()
print(flush=True)
print(f"Final VRAM: {used_final} MiB / {total} MiB", flush=True)
print(flush=True)

# Now do a single long prompt at 160K to see base-to-loaded growth
print("=== Reset and measure fresh 160K load ===", flush=True)
print("Making a single 130K prompt to measure VRAM delta...", flush=True)
time.sleep(2)
used_before, total = nvidia_mem()
try:
    r = send_prompt(130000, "130K")
    used_after, total = nvidia_mem()
    delta = used_after - used_before
    print(f"  Fill={r['pt']:>6} tok | VRAM: {used_before} -> {used_after} (+{delta} MiB)", flush=True)
    print(f"  That's ~{delta/130:.2f} MiB/Ktok", flush=True)
except Exception as e:
    print(f"  130K failed: {str(e)[:80]}", flush=True)

print(flush=True)
print("Done.", flush=True)
