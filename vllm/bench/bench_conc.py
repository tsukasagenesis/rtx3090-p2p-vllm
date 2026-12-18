# Concurrent decode benchmark: N parallel /v1/completions requests (temp 0, ignore_eos),
# reports aggregate tok/s (total generated / wall) and mean per-request decode tok/s.
# usage: python3 -I bench_conc.py N [max_tokens]
import json, os, sys, time, threading, urllib.request
U = "http://127.0.0.1:8090/v1/completions"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
T = int(sys.argv[2]) if len(sys.argv) > 2 else 512
KEY = os.environ["VLLM_API_KEY"]
TOPICS = ["the history of the Roman Empire", "how compilers optimize loops", "the biology of coral reefs",
          "the French Revolution", "how TCP congestion control works", "the life of Marie Curie",
          "the design of relational databases", "the geology of the Alps"]
def req(i, maxt, out):
    p = f"Write a long, detailed essay about {TOPICS[i % len(TOPICS)]}."
    body = {"model": "mistral-5-nano", "prompt": p, "max_tokens": maxt, "temperature": 0, "ignore_eos": True}
    r = urllib.request.Request(U, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t = time.time(); j = json.load(urllib.request.urlopen(r, timeout=1800))
    out[i] = (time.time() - t, j["usage"]["completion_tokens"])
def run(n, maxt):
    out = [None] * n; th = [threading.Thread(target=req, args=(i, maxt, out)) for i in range(n)]
    t = time.time(); [x.start() for x in th]; [x.join() for x in th]; return time.time() - t, out
run(N, 16)  # warm
wall, out = run(N, T)
tot = sum(o[1] for o in out)
print(f"N={N} tokens={tot} wall={wall:.2f}s aggregate={tot/wall:.1f} tok/s  per-req={sum(o[1]/o[0] for o in out)/N:.1f} tok/s")
