import math
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from neuralop.models import GINO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# 1) 固定一套几何：不规则输入点 & 不规则输出点
# -----------------------------
gno_coord_dim = 2
n_in = 150
n_out = 200

# input_geom: (1, n_in, 2)
input_geom = torch.rand(1, n_in, gno_coord_dim)

# output_queries: (1, n_out, 2)
output_queries = torch.rand(1, n_out, gno_coord_dim)

# latent_queries: 规则网格 (1, H, W, 2)
H = W = 32
xs = torch.linspace(0, 1, H)
ys = torch.linspace(0, 1, W)
grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
latent_queries = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

input_geom = input_geom.to(device)
output_queries = output_queries.to(device)
latent_queries = latent_queries.to(device)

# -----------------------------
# 2) 构造一个 toy 数据集：每个样本是一个不同的输入函数 f
#    但坐标(几何)固定不变，这符合当前 GINO 的 batch 约束
# -----------------------------
class ToyOperatorDataset(Dataset):
    def __init__(self, n_samples: int):
        self.n_samples = n_samples

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # 随机生成一组系数，定义一个平滑函数 f(x,y)
        a = torch.randn(1) * 1.0
        b = torch.randn(1) * 1.0
        c = torch.randn(1) * 1.0

        # 在 input_geom 上算 f，作为输入 x
        # f = a*sin(2πx) + b*cos(2πy) + c*sin(2π(x+y))
        xy_in = input_geom.squeeze(0).cpu()
        x_in = xy_in[:, 0]
        y_in = xy_in[:, 1]
        f_in = a * torch.sin(2*math.pi*x_in) + b * torch.cos(2*math.pi*y_in) + c * torch.sin(2*math.pi*(x_in+y_in))
        x = f_in.unsqueeze(-1)  # (n_in, 1)

        # 在 output_queries 上算目标 g = sin(f)
        xy_out = output_queries.squeeze(0).cpu()
        x_out = xy_out[:, 0]
        y_out = xy_out[:, 1]
        f_out = a * torch.sin(2*math.pi*x_out) + b * torch.cos(2*math.pi*y_out) + c * torch.sin(2*math.pi*(x_out+y_out))
        y = torch.sin(f_out).unsqueeze(-1)  # (n_out, 1)

        return x.float(), y.float()

train_ds = ToyOperatorDataset(n_samples=200)
test_ds  = ToyOperatorDataset(n_samples=20)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
test_loader  = DataLoader(test_ds, batch_size=8, shuffle=False)

# -----------------------------
# 3) 创建 GINO 模型
#    关键：gno_coord_dim=2 时，Open3D 邻域搜索不适配 3D，建议关掉
# -----------------------------
model = GINO(
    in_channels=1,
    out_channels=1,
    gno_coord_dim=2,
    gno_use_open3d=False,   # 2D 例子关掉 Open3D
    fno_n_modes=(12, 12),   # 对应 latent grid 的维度
    fno_hidden_channels=32,
    fno_n_layers=3,
    in_gno_radius=0.10,     # toy 例子可以大点
    out_gno_radius=0.10,
    gno_use_torch_scatter=False
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# -----------------------------
# 4) 训练循环：forward(input_geom, latent_queries, output_queries, x=...)
# -----------------------------
def eval_mse():
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b = x_b.to(device)   # (batch, n_in, 1)
            y_b = y_b.to(device)   # (batch, n_out, 1)
            pred = model(
                input_geom=input_geom,
                latent_queries=latent_queries,
                output_queries=output_queries,
                x=x_b,
            )
            loss = loss_fn(pred, y_b)
            total += loss.item()
            count += 1
    return total / max(count, 1)


def plot_learned_vs_data(save_path: Path):
    model.eval()
    with torch.no_grad():
        x_b, y_b = next(iter(test_loader))
        x_b = x_b.to(device)
        y_b = y_b.to(device)
        pred = model(
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
            x=x_b,
        )

    coords = output_queries.squeeze(0).detach().cpu()
    truth = y_b[0, :, 0].detach().cpu()
    learned = pred[0, :, 0].detach().cpu()
    error = learned - truth

    vmin = min(truth.min().item(), learned.min().item())
    vmax = max(truth.max().item(), learned.max().item())
    emax = error.abs().max().item()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    im0 = axes[0].scatter(coords[:, 0], coords[:, 1], c=truth, s=20, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("Data (Ground Truth)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0], shrink=0.9)

    im1 = axes[1].scatter(coords[:, 0], coords[:, 1], c=learned, s=20, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("Learned (Prediction)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1], shrink=0.9)

    im2 = axes[2].scatter(coords[:, 0], coords[:, 1], c=error, s=20, cmap="coolwarm", vmin=-emax, vmax=emax)
    axes[2].set_title("Prediction Error")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    axes[2].set_aspect("equal")
    fig.colorbar(im2, ax=axes[2], shrink=0.9)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"saved plot to: {save_path}")

for epoch in range(1, 21):
    model.train()
    for x_b, y_b in train_loader:
        x_b = x_b.to(device)
        y_b = y_b.to(device)

        pred = model(
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
            x=x_b,
        )
        loss = loss_fn(pred, y_b)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"epoch {epoch:02d} | test_mse={eval_mse():.6f}")

# 推理：给定一个新的输入函数 x_new，就能在任意 output_queries 上预测
plot_path = Path(__file__).resolve().parent / "testGINO_learned_vs_data.png"
plot_learned_vs_data(plot_path)
