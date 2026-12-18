import torch
torch.cuda.init()
print("peer 0->1:", torch.cuda.can_device_access_peer(0, 1))
x = torch.arange(1024, dtype=torch.int32, device=0)   # 4 KB
y = x.to(1); torch.cuda.synchronize(0); torch.cuda.synchronize(1)
print("4KB copy 0->1 correct:", torch.equal(y.cpu(), x.cpu()))
