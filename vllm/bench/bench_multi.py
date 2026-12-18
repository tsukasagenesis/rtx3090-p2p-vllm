# Single-stream decode tok/s on varied prompts (chat API, greedy, ignore_eos). Prints per-prompt tok/s and an output hash.
import hashlib, json, os, time, urllib.request
U = "http://127.0.0.1:8090/v1/chat/completions"; KEY = os.environ["VLLM_API_KEY"]
P = {"fr": "Écris un long essai détaillé en français sur l'histoire de la Révolution française et ses conséquences en Europe.",
     "code": "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, with docstrings and unit tests.",
     "chat": "I'm planning a two-week trip to Japan in spring. Give me a detailed day-by-day itinerary with practical tips."}
def run(p, n):
    body = {"model": "mistral-5-nano", "messages": [{"role": "user", "content": p}], "max_tokens": n, "temperature": 0, "ignore_eos": True}
    r = urllib.request.Request(U, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t = time.time(); j = json.load(urllib.request.urlopen(r, timeout=900)); return time.time() - t, j
out = []; h = hashlib.md5()
for k, p in P.items():
    run(p, 8); t1, _ = run(p, 1); tn, j = run(p, 600)
    m = j["choices"][0]["message"]; h.update(((m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")).encode())
    out.append(f"{k}={(j['usage']['completion_tokens'] - 1) / (tn - t1):.1f}")
print(" ".join(out), "md5=" + h.hexdigest()[:8])
