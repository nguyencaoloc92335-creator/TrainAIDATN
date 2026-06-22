import sys
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# CHẠY RIÊNG SAU KHI TRAIN XONG (tiến trình mới) — tránh freeze trên Windows.
# ==========================================
DATASET_FOLDER = Path(r"E:\Data\AIPython\UltraTrainAI1\YOLO_Experiment\YOLO_Dataset_OBB")
YAML_PATH      = DATASET_FOLDER / "data.yaml"

# Thư mục run của lần train vừa rồi (chứa weights/best.pt).
RUN_DIR = Path(r"E:\Data\AIPython\UltraTrainAI1\YOLO_Experiment\YOLO_Train_Results\Train_CustomAI1_IoU_Aware_RTX5080_FinalData_100000_100_n")

IMGSZ = 800


def find_best(run_dir: Path) -> Path:
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        return best
    # Phòng khi tên run bị Ultralytics thêm hậu tố (…2, …3): tìm best.pt mới nhất.
    cands = list(run_dir.parent.glob("**/weights/best.pt"))
    if not cands:
        print(f"❌ Không tìm thấy best.pt trong {run_dir.parent}")
        sys.exit(1)
    newest = max(cands, key=lambda p: p.stat().st_mtime)
    print(f"⚠️ Không thấy best.pt ở đường dẫn mặc định, dùng bản mới nhất: {newest}")
    return newest


def main():
    best = find_best(RUN_DIR)
    print(f"🏆 Trọng số: {best}")

    model = YOLO(str(best))

    metrics = model.val(
        data=str(YAML_PATH),
        split="test",        # ép dùng images/test
        imgsz=IMGSZ,
        device=0,
        workers=0,           # QUAN TRỌNG: 0 để không treo trên Windows
        batch=8,             # đặt cố định, KHÔNG để -1 (AutoBatch không dùng cho val)
        plots=True,          # vẽ confusion matrix + PR curve cho TEST
        project=str(RUN_DIR.parent),
        name=RUN_DIR.name + "_TEST",
    )

    print("\n" + "=" * 50)
    print("📊 KẾT QUẢ TRÊN TẬP TEST (chạm một lần)")
    print("=" * 50)
    print(f"   mAP50-95 : {metrics.box.map:.4f}")
    print(f"   mAP50    : {metrics.box.map50:.4f}")
    print(f"   mAP75    : {metrics.box.map75:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall   : {metrics.box.mr:.4f}")
    print("\n⚠️ Đây là con số TEST để báo cáo. KHÔNG quay lại chỉnh model theo nó.")


if __name__ == "__main__":
    main()