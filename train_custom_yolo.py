import os
from pathlib import Path

import torch
import torch.multiprocessing as mp

# Vì chạy trong môi trường ảo Editable (-e), import này gọi trực tiếp
# mã nguồn Ultralytics đã can thiệp (nhánh cv_iou IoU-aware).
from ultralytics import YOLO

# ==========================================
# 0. CẤU HÌNH
# ==========================================
DATASET_FOLDER = Path(r"E:\Data\AIPython\UltraTrainAI1\YOLO_Experiment\YOLO_Dataset_OBB")
PROJECT_DIR    = r"E:\Data\AIPython\UltraTrainAI1\YOLO_Experiment\YOLO_Train_Results"
RUN_NAME       = "Train_CustomAI1_IoU_Aware_RTX5080_FinalData_100000_100_n"

MODEL_WEIGHTS  = "yolov8n-obb.pt"   # bản extra-large OBB
IMGSZ          = 800

images_dir = DATASET_FOLDER / "images"
labels_dir = DATASET_FOLDER / "labels"
yaml_path  = DATASET_FOLDER / "data.yaml"


# ==========================================
# 1. KIỂM TRA AN TOÀN — KHÔNG TỰ CHIA LẠI DỮ LIỆU
# ==========================================
# Dữ liệu đã được chia thủ công (tách nền, dọn background, cân tỉ lệ).
# Tuyệt đối KHÔNG shuffle/chia lại, nếu không sẽ phá vỡ việc tách nền train/val/test.
def verify_split():
    print("🔍 Kiểm tra cấu trúc dữ liệu (không tự chia lại)...")
    required = {
        "images/train": images_dir / "train",
        "images/val":   images_dir / "val",
        "images/test":  images_dir / "test",
        "labels/train": labels_dir / "train",
        "labels/val":   labels_dir / "val",
        "labels/test":  labels_dir / "test",
    }
    missing = [name for name, p in required.items() if not p.exists()]
    if missing:
        print("❌ Thiếu các thư mục sau — hãy chia dữ liệu thủ công trước khi train:")
        for m in missing:
            print(f"     - {m}")
        raise SystemExit("Dừng để tránh tự chia lại dữ liệu và phá vỡ việc tách nền.")

    counts = {}
    for split in ["train", "val", "test"]:
        n_img = len([f for f in (images_dir / split).iterdir()
                     if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")])
        n_lbl = len(list((labels_dir / split).glob("*.txt")))
        counts[split] = (n_img, n_lbl)
        status = "✅" if n_img == n_lbl else "⚠️ LỆCH"
        print(f"   {split:5s}: ảnh {n_img:>4} | nhãn {n_lbl:>4}  {status}")
    print("   → Dùng đúng bộ dữ liệu đã chia. OK.\n")
    return counts


# ==========================================
# 2. TẠO data.yaml (CÓ test)
# ==========================================
def ensure_yaml():
    classes_file = DATASET_FOLDER / "classes.txt"
    if classes_file.exists():
        with open(classes_file, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
    else:
        classes = ["board"]

    # Luôn ghi lại để chắc chắn có dòng test (kể cả khi yaml cũ thiếu).
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {DATASET_FOLDER.absolute()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write(f"nc: {len(classes)}\n")
        f.write(f"names: {classes}\n")
    print(f"📄 data.yaml: {len(classes)} lớp {classes}, có khai báo train/val/test.\n")


# ==========================================
# 3. HUẤN LUYỆN (chỉ dùng train + val cho early-stopping)
# ==========================================
def run_custom_training():
    print("🚀 BẮT ĐẦU HUẤN LUYỆN KIẾN TRÚC YOLO TÙY CHỈNH (IoU-aware)...")
    print(f"   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Cảnh báo "missing keys" khi load là BÌNH THƯỜNG (nhánh cv_iou là mới).
    model = YOLO(MODEL_WEIGHTS)

    model.train(
        data=str(yaml_path),
        imgsz=IMGSZ,
        epochs=100000,
        patience=100,

        # --- Phần cứng (RTX 5080) ---
        batch=-1,          # AutoBatch (giữ nguyên)
        device=0,

        # ⬇️ ĐIỂM SỬA DUY NHẤT ĐỂ HẾT TRÀN RAM (không đụng tới công thức train) ⬇️
        # Nguyên nhân tràn: cache=True giữ ảnh trong RAM; khi Windows spawn lại
        # worker ở pha close_mosaic, mỗi worker bị pickle cả khối cache → đỉnh RAM
        # ≈ (kích thước cache) × số worker → chạm trần 31GB → MemoryError.
        # Hạ 8 → 4 làm giảm một nửa hệ số nhân, vẫn GIỮ NGUYÊN cache RAM.
        # Nếu vẫn tràn: hạ tiếp workers=2 (hoặc 0), HOẶC đổi cache="disk".
        workers=8,        
        cache='disk',        

        amp=True,          # mixed precision

        # --- Augmentation (GIỮ NGUYÊN 100% — đây mới là phần quyết định model) ---
        degrees=180.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        erasing=0.4,
        close_mosaic=10,   # tắt mosaic 10 epoch cuối để "hạ cánh" trên ảnh thật

        project=PROJECT_DIR,
        name=RUN_NAME,
    )
    print("🎉 Hoàn tất huấn luyện.\n")

    best = Path(model.trainer.best)   # .../weights/best.pt
    print(f"🏆 Trọng số tốt nhất: {best}")
    return best

# ==========================================
if __name__ == "__main__":
    # Bắt buộc trên Windows: đảm bảo spawn worker an toàn (tránh lỗi pickle/EOF khi đa tiến trình).
    mp.freeze_support()

    verify_split()
    ensure_yaml()
    best = run_custom_training()