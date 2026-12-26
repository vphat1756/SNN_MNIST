import glob
import os
from collections import Counter, deque

import cv2
import numpy as np
import torch

from EventSpikingCNN import EventSpikingCNN


def get_latest_checkpoint(save_dir="checkpoints"):
    files = glob.glob(os.path.join(save_dir, "*.pth"))
    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số .pth nào trong thư mục '{save_dir}'."
        )
    return max(files, key=os.path.getmtime)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = get_latest_checkpoint("checkpoints")
    print(f"Đang nạp trọng số từ: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    T = checkpoint.get("T", 15)

    model = EventSpikingCNN(beta=0.9, num_classes=10).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Sẵn sàng! (T={T}, Test Acc: {checkpoint.get('test_acc', 0):.2f}%)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở webcam.")

    event_buffer = deque(maxlen=T)
    pred_history = deque(maxlen=10)  # Lưu 10 lần dự đoán gần nhất để bỏ phiếu số đông
    last_stable_pred = None

    prev_gray = None
    threshold = 20.0     # Tăng lên 25-30 nếu nền bị nhiễu hạt nhiều
    min_spikes = 3       # Chỉ tin kết quả khi xung cao nhất >= 3

    print("Nhấn 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        box_size = 220
        x1 = w // 2 - box_size // 2
        y1 = h // 2 - box_size // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (34, 34)).astype(np.float32)

        if prev_gray is not None:
            diff = gray - prev_gray
            on_events = (diff > threshold).astype(np.float32)
            off_events = (diff < -threshold).astype(np.float32)
            event_frame = np.stack([on_events, off_events], axis=0)
            event_buffer.append(event_frame)
        prev_gray = gray

        pred_text = "Dang thu thap xung..."
        if len(event_buffer) == T:
            input_np = np.stack(list(event_buffer), axis=0)
            input_tensor = torch.from_numpy(input_np).unsqueeze(1).to(device)

            with torch.no_grad():
                spk_out, sparsity = model(input_tensor)
                out_count = spk_out.sum(dim=0)
                max_spk, predicted = out_count.max(1)

            if max_spk.item() >= min_spikes:
                pred_history.append(predicted.item())
                # Chọn số xuất hiện nhiều nhất trong lịch sử gần nhất
                most_common_num, votes = Counter(pred_history).most_common(1)[0]
                if votes >= 3:  # Cần ít nhất 3 phiếu đồng thuận mới đổi số hiển thị
                    last_stable_pred = most_common_num

            if last_stable_pred is not None:
                pred_text = f"So on dinh: {last_stable_pred} | Xung: {int(max_spk.item())} | Thua: {sparsity:.1f}%"
            else:
                pred_text = f"Chua du tin cay (Xung: {int(max_spk.item())})"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            pred_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        if len(event_buffer) > 0:
            latest = event_buffer[-1]
            vis = np.zeros((34, 34, 3), dtype=np.uint8)
            vis[:, :, 1] = (latest[0] * 255).astype(np.uint8)
            vis[:, :, 2] = (latest[1] * 255).astype(np.uint8)
            vis_big = cv2.resize(vis, (170, 170), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Event Simulation (ON=Green, OFF=Red)", vis_big)

        cv2.imshow("SNN Webcam Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()