import torch, time
# Average time of N back-to-back async 4-byte copies (eager, one stream); P2P minus same-GPU = P2P overhead.
def lat(a, b, n=5000):
    x = torch.zeros(1, device=a); y = torch.zeros(1, device=b)
    with torch.cuda.device(a):
        for _ in range(50): y.copy_(x, non_blocking=True)
        torch.cuda.synchronize(a); torch.cuda.synchronize(b); t = time.perf_counter()
        for _ in range(n): y.copy_(x, non_blocking=True)
        torch.cuda.synchronize(a); torch.cuda.synchronize(b)
    return (time.perf_counter() - t) / n * 1e6
for a, b in ((0, 0), (1, 1), (0, 1), (1, 2), (2, 3), (3, 1), (1, 0)):
    print(f"GPU{a}->GPU{b}: {lat(a, b):.2f} us per 4B copy")
