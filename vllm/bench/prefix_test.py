# Sends the same long prompt twice (+ a follow-up turn) and compares time-to-first-token; reports vLLM prefix-cache counters.
import json, os, random, re, sys, time, urllib.request
U = os.environ.get("U", "http://127.0.0.1:8091"); KEY = os.environ["VLLM_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
def counters():
    t = urllib.request.urlopen(urllib.request.Request(U + "/metrics", headers=H)).read().decode()
    g = lambda n: sum(float(x) for x in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.e+]+)", t, re.M))
    return g("vllm:prefix_cache_queries_total"), g("vllm:prefix_cache_hits_total")
def ask(msgs):
    body = {"model": "mistral-5-nano", "messages": msgs, "max_tokens": 1, "temperature": 0, "reasoning_effort": "low"}
    t = time.time(); j = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H), timeout=3600))
    return time.time() - t, j["usage"]["prompt_tokens"]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
random.seed(time.time()); w = "alpha beta gamma delta river stone lantern harbor copper spice island map".split()
doc = " ".join(random.choice(w) for _ in range(int(n * 0.9)))
m1 = [{"role": "user", "content": doc + "\nSummarize in one word."}]
q0, h0 = counters()
for label, msgs in [("first", m1), ("same again", m1), ("follow-up turn", m1 + [{"role": "assistant", "content": "Words."}, {"role": "user", "content": "And in two words?"}])]:
    dt, pt = ask(msgs); q, h = counters()
    print(f"{label:15s} prompt={pt:6d} time={dt:6.2f}s  cache queried+={q-q0:.0f} hit+={h-h0:.0f}"); q0, h0 = q, h
