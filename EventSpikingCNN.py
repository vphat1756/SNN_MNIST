import os
import random
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dataset_loader import get_nmnist_loaders


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 1. Đạo hàm xấp xỉ ATan (Surrogate Gradient)
class ATanSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha=2.0):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        return (input >= 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        alpha = ctx.alpha
        grad_input = alpha / (2.0 * (1.0 + (torch.pi / 2.0 * alpha * input) ** 2))
        return grad_output * grad_input, None


def spike_fn(x):
    return ATanSurrogate.apply(x)


# 2. Khối nơ-ron rò rỉ (LIF)
class LIFNeuron(nn.Module):
    def __init__(self, beta=0.9, threshold=1.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold

    def forward(self, x, mem):
        mem = self.beta * mem + x
        spk = spike_fn(mem - self.threshold)
        mem = mem - spk * self.threshold  # Soft reset (xả bớt đúng bằng ngưỡng)
        return spk, mem


# 3. Kiến trúc EventSpikingCNN (18.318 tham số)
class EventSpikingCNN(nn.Module):
    def __init__(self, beta=0.9, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 12, kernel_size=5)    # 2 kênh ON/OFF -> 12 kênh (612 tham số)
        self.lif1 = LIFNeuron(beta=beta)
        self.pool1 = nn.MaxPool2d(2)                    # 30x30 -> 15x15

        self.conv2 = nn.Conv2d(12, 32, kernel_size=4)   # 12 kênh -> 32 kênh (6.176 tham số)
        self.lif2 = LIFNeuron(beta=beta)
        self.pool2 = nn.MaxPool2d(2)                    # 12x12 -> 6x6

        self.fc = nn.Linear(32 * 6 * 6, num_classes)    # 1.152 -> 10 (11.530 tham số)
        self.lif3 = LIFNeuron(beta=beta)

    def forward(self, x):
        # x có shape: [T, B, 2, 34, 34]
        T, B, _, _, _ = x.shape
        device = x.device

        mem1 = torch.zeros(B, 12, 30, 30, device=device)
        mem2 = torch.zeros(B, 32, 12, 12, device=device)
        mem3 = torch.zeros(B, 10, device=device)

        spk_rec = []
        s1_sum, n1_sum = 0.0, 0.0
        s2_sum, n2_sum = 0.0, 0.0
        s3_sum, n3_sum = 0.0, 0.0

        for t in range(T):
            cur1 = self.conv1(x[t])
            spk1, mem1 = self.lif1(cur1, mem1)
            out1 = self.pool1(spk1)

            cur2 = self.conv2(out1)
            spk2, mem2 = self.lif2(cur2, mem2)
            out2 = self.pool2(spk2)

            flat = out2.view(B, -1)
            cur3 = self.fc(flat)
            spk3, mem3 = self.lif3(cur3, mem3)

            spk_rec.append(spk3)

            # Thống kê độ thưa xung riêng cho từng tầng
            s1_sum += spk1.sum().item()
            n1_sum += spk1.numel()
            s2_sum += spk2.sum().item()
            n2_sum += spk2.numel()
            s3_sum += spk3.sum().item()
            n3_sum += spk3.numel()

        spk_out = torch.stack(spk_rec, dim=0)  # [T, B, 10]
        sparsity_dict = {
            "lif1": (1.0 - s1_sum / n1_sum) * 100.0,
            "lif2": (1.0 - s2_sum / n2_sum) * 100.0,
            "lif3": (1.0 - s3_sum / n3_sum) * 100.0,
            "hidden_avg": (1.0 - (s1_sum + s2_sum) / (n1_sum + n2_sum)) * 100.0,
        }
        return spk_out, sparsity_dict


def evaluate(model, loader, device, desc=""):
    model.eval()
    correct = 0
    total = 0
    sp_sums = {"lif1": 0.0, "lif2": 0.0, "lif3": 0.0, "hidden_avg": 0.0}
    num_batches = 0

    with torch.no_grad():
        for data, targets in tqdm(loader, desc=desc, leave=False):
            data = data.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            spk_out, sparsity_dict = model(data)
            out_count = spk_out.sum(dim=0)
            _, predicted = out_count.max(1)

            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            for k in sp_sums:
                sp_sums[k] += sparsity_dict[k]
            num_batches += 1

    acc = (correct / total) * 100.0
    avg_sparsity = {k: v / num_batches for k, v in sp_sums.items()}
    return acc, avg_sparsity


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy trên thiết bị: {device}")

    # Cấu hình siêu tham số
    T = 15
    batch_size = 64
    epochs = 5
    lr = 1e-3
    val_ratio = 0.1
    seeds = [42, 123, 2026]

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    test_accs = []
    test_sparsities = {"lif1": [], "lif2": [], "lif3": [], "hidden_avg": []}

    for seed in seeds:
        print(f"\n==================== SEED = {seed} ====================")
        set_seed(seed)

        # Nạp 3 tập độc lập: Train (90%), Validation (10%), Test (chuẩn N-MNIST)
        train_loader, val_loader, test_loader = get_nmnist_loaders(
            data_dir="./data",
            cache_dir="./cache/nmnist",
            T=T,
            batch_size=batch_size,
            num_workers=4,
            val_ratio=val_ratio,
            seed=seed,
        )

        model = EventSpikingCNN(beta=0.9, num_classes=10).to(device)
        if seed == seeds[0]:
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Tổng số tham số: {total_params}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_ckpt_path = os.path.join(save_dir, f"best_snn_{run_timestamp}_seed{seed}.pth")

        for epoch in range(1, epochs + 1):
            # --- 1. HUẤN LUYỆN (chỉ trên tập Train) ---
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            pbar = tqdm(train_loader, desc=f"[Seed {seed}] Epoch {epoch:02d}/{epochs:02d} [Train]")
            for data, targets in pbar:
                data = data.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad()
                spk_out, _ = model(data)
                out_count = spk_out.sum(dim=0)
                loss = criterion(out_count, targets)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * targets.size(0)
                _, predicted = out_count.max(1)
                train_total += targets.size(0)
                train_correct += (predicted == targets).sum().item()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = train_loss / train_total
            train_acc = (train_correct / train_total) * 100.0

            # --- 2. KIỂM ĐỊNH (chỉ dùng Validation để chọn model tốt nhất) ---
            val_acc, val_sp = evaluate(
                model, val_loader, device, desc=f"[Seed {seed}] Epoch {epoch:02d}/{epochs:02d} [Val]"
            )

            print(
                f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | "
                f"Sparsity (LIF1/LIF2/LIF3): {val_sp['lif1']:.1f}% / {val_sp['lif2']:.1f}% / {val_sp['lif3']:.1f}% "
                f"(Ẩn TB: {val_sp['hidden_avg']:.1f}%)"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                    "seed": seed,
                    "T": T,
                }, best_ckpt_path)

        # --- 3. ĐÁNH GIÁ CUỐI CÙNG (nạp model tốt nhất từ Val, đo Test ĐÚNG 1 LẦN) ---
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        final_test_acc, final_test_sp = evaluate(
            model, test_loader, device, desc=f"[Seed {seed}] Final [Test]"
        )

        # Cập nhật thêm test_acc vào checkpoint để tiện lưu trữ
        ckpt["test_acc"] = final_test_acc
        ckpt["test_sparsity"] = final_test_sp
        torch.save(ckpt, best_ckpt_path)

        test_accs.append(final_test_acc)
        for k in test_sparsities:
            test_sparsities[k].append(final_test_sp[k])

        print(
            f"--> [Seed {seed}] Best Val: {best_val_acc:.2f}% (epoch {ckpt['epoch']}) | "
            f"Final Test: {final_test_acc:.2f}% | "
            f"Test Sparsity (LIF1/LIF2/LIF3): "
            f"{final_test_sp['lif1']:.2f}% / {final_test_sp['lif2']:.2f}% / {final_test_sp['lif3']:.2f}% "
            f"(Ẩn TB: {final_test_sp['hidden_avg']:.2f}%)"
        )

    # --- 4. TỔNG HỢP TRUNG BÌNH ± ĐỘ LỆCH CHUẨN (MEAN ± STD) QUA 3 SEED ---
    mean_acc = np.mean(test_accs)
    std_acc = np.std(test_accs, ddof=1)

    print("\n==================== KẾT QUẢ TỔNG HỢP (3 SEEDS) ====================")
    print(f"Các seed đã chạy : {seeds}")
    print(f"Test Accuracy    : {mean_acc:.2f}% ± {std_acc:.2f}%")
    for k, label in [
        ("lif1", "Sparsity LIF1    "),
        ("lif2", "Sparsity LIF2    "),
        ("lif3", "Sparsity LIF3    "),
        ("hidden_avg", "Sparsity Ẩn TB   "),
    ]:
        print(f"{label}: {np.mean(test_sparsities[k]):.2f}% ± {np.std(test_sparsities[k], ddof=1):.2f}%")


if __name__ == "__main__":
    main()