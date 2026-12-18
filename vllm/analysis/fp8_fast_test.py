import sys, torch, triton, triton.language as tl
sys.path.insert(0, "/opt/mistral5-vllm")
from vllm.v1.attention.ops.fp8_sw import e4m3_bits_to_f32

@triton.jit
def e4m3_bits_to_f32_fast(u):
    # Branch-free (Marlin/FlashInfer style): place sign + 7 exp/mantissa bits into fp16, then x256.
    # Exact for every e4m3 normal and subnormal; 0x7f/0xff decode as +-480 like the current code.
    v = u.to(tl.int16)
    h = ((v & 0x80) << 8) | ((v & 0x7F) << 7)
    return h.to(tl.float16, bitcast=True).to(tl.float32) * 256.0

@triton.jit
def k_cur(x, y, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); m = o < n
    tl.store(y + o, e4m3_bits_to_f32(tl.load(x + o, mask=m)).to(tl.bfloat16), mask=m)

@triton.jit
def k_fast(x, y, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); m = o < n
    tl.store(y + o, e4m3_bits_to_f32_fast(tl.load(x + o, mask=m)).to(tl.bfloat16), mask=m)

allb = torch.arange(256, dtype=torch.uint8, device="cuda")
for name, k in (("current", k_cur), ("fast", k_fast)):
    y = torch.empty(256, dtype=torch.bfloat16, device="cuda"); k[(1,)](allb, y, 256, B=256)
    ref = allb.view(torch.float8_e4m3fn).to(torch.bfloat16)
    ok = [(i) for i in range(256) if i not in (0x7F, 0xFF) and y[i].view(torch.int16).item() != ref[i].view(torch.int16).item()]
    print(f"{name}: bit mismatches vs torch on 254 non-NaN codes: {len(ok)}; 0x7f->{y[0x7F].item()}")
n = 1 << 28
x = torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda"); y = torch.empty(n, dtype=torch.bfloat16, device="cuda")
for name, k in (("current", k_cur), ("fast", k_fast)):
    f = lambda: k[(triton.cdiv(n, 4096),)](x, y, n, B=4096)
    ms = triton.testing.do_bench(f, warmup=50, rep=300)
    print(f"{name}: {ms:.3f} ms for 256M bytes -> {n*3/ms/1e6:.0f} GB/s effective")
