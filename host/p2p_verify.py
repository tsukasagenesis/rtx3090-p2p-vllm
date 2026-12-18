import torch, time, itertools
n = torch.cuda.device_count(); print("GPUs", n, torch.__version__, torch.version.cuda)
for a, b in itertools.permutations(range(n), 2):
    can = torch.cuda.can_device_access_peer(a, b)
    x = torch.randint(0, 2**31-1, (64*1024*1024,), dtype=torch.int32, device=a)  # 256 MiB
    y = x.to(b); torch.cuda.synchronize(a); torch.cuda.synchronize(b)
    ok = torch.equal(y.cpu(), x.cpu())
    t = time.perf_counter()
    for _ in range(10): y.copy_(x, non_blocking=True)
    torch.cuda.synchronize(a); torch.cuda.synchronize(b)
    bw = 10 * x.numel() * 4 / (time.perf_counter() - t) / 1e9
    print(f"{a}->{b} peer={can} correct={ok} {bw:.1f} GB/s")
