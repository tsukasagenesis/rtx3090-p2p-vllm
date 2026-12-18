import json, glob, re, collections, sys
f = sorted(glob.glob("/tmp/prof/*tp0*trace.json"))[0]
ev = json.load(open(f))["traceEvents"]
k = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
mem = [e for e in ev if e.get("cat") in ("gpu_memcpy", "gpu_memset") and e.get("ph") == "X"]
steps = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and re.search(r"execute_model|model_forward|step", e.get("name", ""))], key=lambda e: e["ts"])
names = collections.Counter(e["name"] for e in steps)
print("gpu annotations:", names.most_common(6))
def cat(n):
    l = n.lower()
    rules = [("all-reduce (custom)", r"cross_device_reduce|allreduce|all_reduce"), ("nccl", r"nccl"),
             ("moe routed (humming W4A16)", r"humming"), ("marlin W8A16 gemm", r"marlin"),
             ("attention / indexer (triton)", r"mqa|indexer|attn|attention|fp8_rows|_compute_fp8|gather"),
             ("gdn / linear-attn", r"gdp|gdn|gated|delta|chunk|recurrent|conv1d|causal_conv"),
             ("cublas/cutlass gemm", r"gemm|cutlass|sm80_xmma|ampere_|cublas|s16816|splitk"),
             ("moe routing/topk/align", r"topk|moe|align|route|expert|softmax|sort"),
             ("norm / elementwise", r"norm|elementwise|vectorized|act_and_mul|silu|rotary|copy|cat|index|fill|reduce_kernel|triton_poi|triton_per|triton_red")]
    for c, rx in rules:
        if re.search(rx, l): return c
    return "other"
t0 = min(e["ts"] for e in k); t1 = max(e["ts"] + e["dur"] for e in k)
by = collections.defaultdict(lambda: [0.0, 0]); top = collections.defaultdict(lambda: [0.0, 0])
for e in k:
    c = cat(e["name"]); by[c][0] += e["dur"]; by[c][1] += 1
    top[e["name"][:90]][0] += e["dur"]; top[e["name"][:90]][1] += 1
busy = sum(v[0] for v in by.values())
# merged busy intervals (kernels can overlap across streams)
iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in k + mem); merged = 0; cs, ce = iv[0]
for s, e_ in iv[1:]:
    if s > ce: merged += ce - cs; cs, ce = s, e_
    else: ce = max(ce, e_)
merged += ce - cs
span = t1 - t0
print(f"window {span/1e3:.1f} ms, GPU busy (merged) {merged/1e3:.1f} ms = {100*merged/span:.0f}%, idle {100-100*merged/span:.0f}%; kernels {len(k)}")
print(f"{'category':32s} {'ms':>8s} {'%busy':>6s} {'count':>7s} {'avg us':>7s}")
for c, (d, n) in sorted(by.items(), key=lambda x: -x[1][0]):
    print(f"{c:32s} {d/1e3:8.1f} {100*d/busy:6.1f} {n:7d} {d/n:7.1f}")
print("\nTop kernels:")
for nme, (d, n) in sorted(top.items(), key=lambda x: -x[1][0])[:22]:
    print(f"{d/1e3:7.1f} ms {100*d/busy:5.1f}% n={n:6d} avg={d/n:6.1f}us  {nme}")
# gaps between consecutive kernels on the main stream
st = collections.Counter(e["args"].get("stream") for e in k); main = st.most_common(1)[0][0]
mk = sorted((e for e in k if e["args"].get("stream") == main), key=lambda e: e["ts"])
gaps = [b["ts"] - (a["ts"] + a["dur"]) for a, b in zip(mk, mk[1:])]
small = [g for g in gaps if 0 < g < 50]; big = [g for g in gaps if g >= 50]
print(f"\nmain stream {main}: kernels {len(mk)}, streams {dict(st.most_common(4))}")
print(f"gaps <50us: n={len(small)} total {sum(small)/1e3:.1f} ms (avg {sum(small)/max(1,len(small)):.1f} us); gaps >=50us: n={len(big)} total {sum(big)/1e3:.1f} ms")
print("largest gaps (us):", sorted(big)[-10:])
