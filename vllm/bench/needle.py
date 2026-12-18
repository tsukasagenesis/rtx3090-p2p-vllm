# Needle-in-a-haystack: hide a code at DEPTH in ~N tokens of filler, ask for it. Reports token count, time to answer, correctness.
import json, os, random, sys, time, urllib.request
U = "http://127.0.0.1:8090"; KEY = os.environ["VLLM_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
def post(path, body, timeout=3600):
    r = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers=H)
    return json.load(urllib.request.urlopen(r, timeout=timeout))
target, depth = int(sys.argv[1]), float(sys.argv[2])
random.seed(target)
words = ("the quick brown fox jumps over a lazy dog while river stones whisper under ancient bridges and quiet "
         "lanterns glow across harbor towns where merchants trade spices silk copper tea and maps of distant islands").split()
def sent(): return " ".join(random.choice(words) for _ in range(random.randint(8, 18))).capitalize() + "."
code = f"{random.randint(1000,9999)}-{random.choice(['ZEBRA','OTTER','FALCON','MAPLE'])}-{random.randint(10,99)}"
needle = f"Important: the secret launch code for Project Heron is {code}."
para = [sent() for _ in range(4000)]
blk = " ".join(para); per = len(post("/tokenize", {"model": "mistral-5-nano", "prompt": blk})["tokens"]) / len(para)
n = int(target / per); sents = [para[i % len(para)] for i in range(n)]
sents.insert(int(n * depth), needle); doc = " ".join(sents)
q = "\n\nQuestion: What is the secret launch code for Project Heron? Reply with just the code."
msgs = [{"role": "user", "content": doc + q}]
t = time.time()
j = post("/v1/chat/completions", {"model": "mistral-5-nano", "messages": msgs, "max_tokens": 300, "temperature": 0, "reasoning_effort": "low"})
dt = time.time() - t; m = j["choices"][0]["message"]; ans = (m.get("content") or "").strip()
pt = j["usage"]["prompt_tokens"]
print(f"prompt={pt} tokens depth={depth:.0%} time={dt:.1f}s (~{pt/dt:.0f} tok/s read) correct={code in ans} answer={ans[:60]!r}")
