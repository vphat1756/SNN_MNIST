# SNN_MNIST — Event-Driven Spiking CNN on N-MNIST

Dự án triển khai mô hình **Spiking Neural Network (SNN)** thuần theo hướng sự kiện (`EventSpikingCNN`) nhận dạng chữ số viết tay trên bộ dữ liệu camera sự kiện **N-MNIST** (2 kênh `ON/OFF`, kích thước `34 × 34`), kèm theo công cụ demo tương tác trực tiếp bằng Paint và Webcam.

Mạng sử dụng **18.318 tham số**, huấn luyện trực tiếp bằng **Surrogate Gradient (`ATan`)** và **BPTT** trên PyTorch.

---

## Kiến trúc mô hình (`EventSpikingCNN`)

Mô hình gồm 2 khối tích chập (`conv1`, `conv2`), 1 tầng phân loại tuyến tính (`fc`) và **3 tầng nơ-ron rò rỉ `LIFNeuron`** (`lif1`, `lif2`, `lif3`) sử dụng cơ chế *soft reset*:

| Tầng | Cấu trúc | Kích thước đầu ra | Ghi chú |
| :--- | :--- | :--- | :--- |
| Input | Sự kiện `ON/OFF` qua $T$ bước thời gian | `[T, B, 2, 34, 34]` | Lọc nhiễu `Denoise(10000)` + `ToFrame` |
| Block 1 | `Conv2d(2, 12, k=5)` → `LIFNeuron` → `MaxPool2d(2)` | `[B, 12, 15, 15]` | 612 tham số |
| Block 2 | `Conv2d(12, 32, k=4)` → `LIFNeuron` → `MaxPool2d(2)` | `[B, 32, 6, 6]` | 6.176 tham số |
| Classifier | `Linear(1152, 10)` → `LIFNeuron` | `[B, 10]` | 11.530 tham số |
| **Tổng cộng** | **EventSpikingCNN** | **10 lớp (0–9)** | **18.318 tham số** |

* **Luồng tính toán theo thời gian ($T = 15$):** Ở mỗi bước thời gian $t \in [0, T-1]$, dữ liệu `x[t]` đi xuyên qua mạng dùng chung trọng số, tích lũy điện thế màng theo phương trình $mem_t = \beta \cdot mem_{t-1} + cur_t$ ($\beta = 0.9$, ngưỡng $V_{th} = 1.0$) và phát xung nhị phân `0/1` sang tầng kế tiếp.
* **Quyết định phân loại:** Cộng tổng số xung đầu ra tại tầng `lif3` qua $T$ bước thời gian (`spk_out.sum(dim=0)`).
* **Công thức độ thưa xung (Spike Sparsity):**
  $$\text{Sparsity (\%)} = \left(1 - \frac{\sum s}{\text{Tổng số nơ-ron} \times T}\right) \times 100\%$$
  Mã nguồn thống kê chi tiết độ thưa xung cho từng tầng (`lif1`, `lif2`, `lif3`) và trung bình hai tầng ẩn (`lif1 + lif2`).

---

## Cấu trúc thư mục

```text
SNN_MNIST/
├── dataset_loader.py     # Nạp N-MNIST (Tonic), DiskCachedDataset, chia Train/Val (90/10)
├── EventSpikingCNN.py    # Kiến trúc SNN, ATanSurrogate, huấn luyện 3 seed & log sparsity từng tầng
├── paint_demo.py         # Demo vẽ chữ số trực tiếp
├── webcam_demo.py        # Demo nhận dạng thời gian thực qua webcam
├── .gitignore            # Loại trừ data/, cache/, checkpoints/, *.pth
└── README.md
