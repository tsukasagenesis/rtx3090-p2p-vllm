import torch, triton, triton.language as tl
@triton.jit
def e4m3_to_f32(u):
    # u: uint8 tensor holding float8_e4m3fn bits -> fp32 (no NaN handling: 0x7f/0xff)
    u = u.to(tl.int32)
    s = (u >> 7) & 1; e = (u >> 3) & 0xF; m = u & 0x7
    # normal: (1+m/8)*2^(e-7); subnormal (e==0): m/8*2^-6
    f_norm = (8 + m).to(tl.float32) * tl.exp2((e - 10).to(tl.float32))
    f_sub = m.to(tl.float32) * 0.001953125  # 2^-9
    f = tl.where(e == 0, f_sub, f_norm)
    return tl.where(s == 1, -f, f)
@triton.jit
def f32_to_e4m3(x):
    # round-to-nearest-even fp32 -> e4m3fn bits (saturating to 448)
    x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    b = x.to(tl.int32, bitcast=True)
    s = (b >> 31) & 1
    a = tl.abs(x)
    ab = a.to(tl.int32, bitcast=True)
    E = (ab >> 23) & 0xFF
    # normal range e4m3: exp >= -6 -> E >= 121
    # normal: keep 3 mantissa bits with RNE
    mant = ab & 0x7FFFFF
    rnd = ((mant >> 20) & 1) + 0x7FFFF
    v = ab + rnd
    En = (v >> 23) & 0xFF
    mn = (v >> 20) & 0x7
    norm = ((En - 120) << 3) | mn
    # subnormal: value / 2^-9 rounded RNE to integer 0..7(8 -> becomes min normal 0x08)
    q = a * 512.0
    qi = tl.extra.cuda.libdevice.rint(q).to(tl.int32)
    sub = qi
    r = tl.where(E >= 121, norm, sub)
    return (r | (s << 7)).to(tl.uint8)
@triton.jit
def k(x, y, z, N: tl.constexpr):
    o = tl.arange(0, N)
    tl.store(y + o, f32_to_e4m3(tl.load(x + o)))
    tl.store(z + o, e4m3_to_f32(tl.load(y + o)))
N=1<<16
x=torch.randn(N,device='cuda')*torch.logspace(-4,2.7,N,device='cuda')
x[:16]=torch.tensor([0,1e-6,-0.0019,0.0039,500,-500,448,-448,1,-1,0.5,3.14,2**-9,2**-10,2**-8,1.5*2**-9],device='cuda')
y=torch.empty(N,dtype=torch.uint8,device='cuda'); z=torch.empty(N,device='cuda')
k[(1,)](x,y,z,N)
ref=x.clamp(-448,448).to(torch.float8_e4m3fn)
print("encode bits mismatch:", (y!=ref.view(torch.uint8)).sum().item(), "/", N)
print("decode maxerr:", (z-ref.float()).abs().max().item())
