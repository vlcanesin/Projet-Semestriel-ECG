import torch, time

for dev in ["cpu", "cuda", "mps"]:
    if dev == "mps" and not torch.backends.mps.is_available():
        continue
    device = torch.device(dev)
    x = torch.randn(10000, 10000, device=device)
    torch.cuda.synchronize() if dev == "cuda" else None
    start = time.time()
    for _ in range(50):
        y = x @ x
    torch.cuda.synchronize() if dev == "cuda" else None
    print(f"{dev.upper()} time: {time.time() - start:.3f}s")
