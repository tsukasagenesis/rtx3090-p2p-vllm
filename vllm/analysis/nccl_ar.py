# NCCL all-reduce latency microbench (vLLM PyNccl, as the server uses): bf16 [T,3072].
# Measures eager (host-launched) and CUDA-graph-replayed (50 ARs per graph) latency per AR.
# launch: torchrun --nproc-per-node W nccl_ar.py LABEL
import os, sys, time, torch, torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
label = sys.argv[1] if len(sys.argv) > 1 else ""
dist.init_process_group("gloo")
r = dist.get_rank(); w = dist.get_world_size(); torch.cuda.set_device(r)
comm = PyNcclCommunicator(dist.group.WORLD, device=r)
SIZES = [1, 4, 16, 32, 128]
res = {}
for T in SIZES:
    x = torch.randn(T, 3072, dtype=torch.bfloat16, device="cuda"); y = torch.empty_like(x)
    for _ in range(20): comm.all_reduce(x, y)
    torch.cuda.synchronize(); dist.barrier()
    n = 300; t = time.perf_counter()
    for _ in range(n): comm.all_reduce(x, y)
    torch.cuda.synchronize(); eager = (time.perf_counter() - t) / n * 1e6
    g = torch.cuda.CUDAGraph(); k = 50
    with torch.cuda.graph(g):
        for _ in range(k): comm.all_reduce(x, y)
    torch.cuda.synchronize(); dist.barrier()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); dist.barrier()
    reps = 20; t = time.perf_counter()
    for _ in range(reps): g.replay()
    torch.cuda.synchronize(); graph = (time.perf_counter() - t) / (reps * k) * 1e6
    res[T] = (eager, graph)
if r == 0:
    print(f"{label:34s} W={w} " + " ".join(f"T{T}:{e:.0f}/{g:.0f}" for T, (e, g) in res.items()) + "  (us/AR eager/graph)", flush=True)
