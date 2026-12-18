import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl"); r = dist.get_rank(); torch.cuda.set_device(r)
for mb in (1, 16, 256):
    x = torch.ones(mb * 2**20 // 2, dtype=torch.bfloat16, device=r)
    for _ in range(5): dist.all_reduce(x)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 20
    for _ in range(n): dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / n
    ok = torch.allclose(x[:8].float(), torch.full((8,), 4.0 ** (n + 5), device=r)) if mb == 1 else True
    if r == 0: print(f"{os.environ.get('LABEL')}: {mb:4d} MiB  {dt*1e3:7.2f} ms  busbw {2*3/4*x.numel()*2/dt/1e9:6.1f} GB/s")
dist.destroy_process_group()
