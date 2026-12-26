import glob
import os
import cv2
import numpy as np
import torch

from EventSpikingCNN import EventSpikingCNN


def get_latest_checkpoint(save_dir="checkpoints"):
    files = glob.glob(os.path.join(save_dir, "*.pth"))
    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số .pth nào trong '{save_dir}'."
        )
    return max(files, key=os.path.getmtime)


def image_to_event_frames(gray_34, T=15, threshold=20.0):
    """
    Giả lập chuyển động quét (saccade) trên ảnh tĩnh từ Paint
    để tạo chuỗi T khung hình sự kiện 2 kênh [ON, OFF] giống N-MNIST.
    """
    # Tạo quỹ đạo dịch chuyển nhẹ (dx, dy) quanh tâm giống kiểu quét tam giác
    offsets = []
    for t in range(T):
        if t < T // 3:
            dx, dy = int(round(t * 0.6)), int(round(t * 0.6))
        elif t < 2 * T // 3:
            dx, dy = int(round((t - T // 3) * -0.6 + 3)), 3
        else:
            dx, dy = int(round((t - 2 * T // 3) * 0.3)), int(round(3 - (t - 2 * T // 3) * 0.6))
        offsets.append((dx, dy))

    frames = []
    prev = gray_34.astype(np.float32)

    for dx, dy in offsets:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(
            gray_34, M, (34, 34), borderMode=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(np.float32)

        diff = shifted - prev
        on_ev = (diff > threshold).astype(np.float32)
        off_ev = (diff < -threshold).astype(np.float32)
        frames.append(np.stack([on_ev, off_ev], axis=0))  # [2, 34, 34]
        prev = shifted

    return np.stack(frames, axis=0)  # [T, 2, 34, 34]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = get_latest_checkpoint("checkpoints")
    print(f"Đang nạp trọng số từ: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    T = checkpoint.get("T", 15)

    model = EventSpikingCNN(beta=0.9, num_classes=10).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    canvas_size = 340
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    drawing = False
    last_pt = None

    def draw_callback(event, x, y, flags, param):
        nonlocal drawing, last_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            last_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            cv2.line(canvas, last_pt, (x, y), 255, thickness=22)
            last_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            last_pt = None

    win_name = "Ve chu so (Space: Doan | C: Xoa | Q: Thoat)"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, draw_callback)

    result_text = "Hay ve mot chu so roi nhan Space"

    while True:
        display = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            display, result_text, (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
        )
        cv2.imshow(win_name, display)

        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas[:] = 0
            result_text = "Da xoa. Hay ve chu so moi!"
        elif key == ord(" "):
            # Resize về 34x34 đúng chuẩn N-MNIST và tạo chuỗi xung giả lập
            gray_34 = cv2.resize(canvas, (34, 34), interpolation=cv2.INTER_AREA)
            event_seq = image_to_event_frames(gray_34, T=T)

            input_tensor = torch.from_numpy(event_seq).unsqueeze(1).to(device)  # [T, 1, 2, 34, 34]
            with torch.no_grad():
                spk_out, sparsity = model(input_tensor)
                out_count = spk_out.sum(dim=0)
                max_spk, predicted = out_count.max(1)

            result_text = f"Du doan: {predicted.item()} | Xung: {int(max_spk.item())} | Thua: {sparsity:.1f}%"

            # Hiển thị thêm khung hình xung mô phỏng ở bước giữa
            mid_ev = event_seq[T // 2]
            vis = np.zeros((34, 34, 3), dtype=np.uint8)
            vis[:, :, 1] = (mid_ev[0] * 255).astype(np.uint8)  # ON - Xanh lá
            vis[:, :, 2] = (mid_ev[1] * 255).astype(np.uint8)  # OFF - Đỏ
            cv2.imshow("Event Simulation", cv2.resize(vis, (170, 170), interpolation=cv2.INTER_NEAREST))

            canvas[:] = 0

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()