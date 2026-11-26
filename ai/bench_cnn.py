"""V100 训练能力基准测试。

用途：确认这台机器（Tesla V100-SXM2-16GB, sm_70）真的能跑 CNN 训练，
并给出「每秒能处理多少样本」这个决定后续方案可行性的数字。

输入张量形状按红警2 的空间状态编码来设定（例：16 通道 x 64x64 网格），
模型是一个轻量卷积编码器 + 小策略头，量级与将来做 bot 时接近。
"""

import time

import torch
import torch.nn as nn


class SpatialEncoder(nn.Module):
    def __init__(self, in_ch: int, n_actions: int = 32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(inplace=True),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.head(self.body(x))


def run(device, amp: bool, batch: int, in_ch: int, grid: int, iters: int = 60):
    model = SpatialEncoder(in_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    x = torch.randn(batch, in_ch, grid, grid, device=device)
    y = torch.randn(batch, 32, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # 预热（CUDA 首次调用要编译内核，不计入统计）
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    del model, opt, x, y
    torch.cuda.empty_cache()
    return n_params, iters / dt, iters * batch / dt


def main():
    print(f"torch        : {torch.__version__}  (cuda build {torch.version.cuda})")
    print(f"cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用，停止")

    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(0)
    print(f"device       : {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}")
    print(f"vram total   : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
    print()

    # 一个真实的卷积前向，确认 sm_70 内核确实存在（不是「没有可用内核映像」）
    smoke = SpatialEncoder(16).to(dev)
    out = smoke(torch.randn(2, 16, 64, 64, device=dev))
    torch.cuda.synchronize()
    print(f"smoke forward: ok, output shape {tuple(out.shape)}")
    del smoke, out
    torch.cuda.empty_cache()

    for amp in (False, True):
        tag = "AMP/fp16" if amp else "fp32    "
        for batch, grid in ((64, 64), (256, 64)):
            params, it_s, samp_s = run(dev, amp, batch, 16, grid)
            print(f"{tag} | batch {batch:>3} {grid}x{grid} | params {params/1e6:.2f}M | "
                  f"{it_s:6.1f} it/s | {samp_s:8.0f} samples/s")

    print()
    print(f"peak vram    : {torch.cuda.max_memory_allocated(0) / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
