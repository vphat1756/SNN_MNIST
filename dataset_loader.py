import tonic
import tonic.transforms as transforms
from tonic import DiskCachedDataset
import torch
from torch.utils.data import DataLoader, random_split


def get_nmnist_loaders(
    data_dir="./data",
    cache_dir="./cache/nmnist",
    T=15,
    batch_size=64,
    num_workers=4,
    val_ratio=0.1,
    seed=42,
):
    sensor_size = tonic.datasets.NMNIST.sensor_size
    frame_transform = transforms.Compose([
        transforms.Denoise(filter_time=10000),
        transforms.ToFrame(sensor_size=sensor_size, n_time_bins=T),
    ])

    trainset = tonic.datasets.NMNIST(
        save_to=data_dir, train=True, transform=frame_transform
    )
    testset = tonic.datasets.NMNIST(
        save_to=data_dir, train=False, transform=frame_transform
    )

    # Bọc DiskCachedDataset để cache dữ liệu đã chuyển đổi sang ổ cứng
    cached_trainset = DiskCachedDataset(
        trainset, cache_path=f"{cache_dir}_T{T}/train"
    )
    cached_testset = DiskCachedDataset(
        testset, cache_path=f"{cache_dir}_T{T}/test"
    )

    # Chia tập Training ban đầu thành Training (90%) và Validation (10%) độc lập theo seed
    # Tập Test chuẩn của N-MNIST được giữ nguyên hoàn toàn
    total_train = len(cached_trainset)
    val_size = int(total_train * val_ratio)
    train_size = total_train - val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        cached_trainset, [train_size, val_size], generator=generator
    )

    collate_fn = tonic.collation.PadTensors(batch_first=False)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        cached_testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader