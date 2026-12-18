# Read safetensors headers only (no tensor data) and group bytes by component.
import json, struct, sys, os, re, collections
D = sys.argv[1]
cat = collections.Counter(); cnt = collections.Counter()
examples = {}
for f in sorted(os.listdir(D)):
    if not f.endswith(".safetensors"): continue
    with open(os.path.join(D, f), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__": continue
        b = v["data_offsets"][1] - v["data_offsets"][0]
        if "vision" in k or "patch_merger" in k or "pre_mm" in k: c = "vision"
        elif k.startswith("mtp") or ".mtp" in k: c = "mtp"
        elif "experts" in k and "shared" not in k: c = "routed_experts"
        elif "shared" in k: c = "shared_expert"
        elif "tok_embeddings" in k or "embed" in k: c = "embedding"
        elif k.startswith("output") or "lm_head" in k: c = "lm_head"
        elif "gate" in k and "experts" not in k and re.search(r"router|\.gate\.", k): c = "router"
        else: c = "trunk_other"
        cat[c] += b; cnt[c] += 1; examples.setdefault(c, (k, v["dtype"], v["shape"]))
tot = sum(cat.values())
for c, b in cat.most_common():
    print(f"{c:16s} {b/2**30:7.2f} GiB  {cnt[c]:6d} tensors  e.g. {examples[c]}")
print(f"{'TOTAL':16s} {tot/2**30:7.2f} GiB")
