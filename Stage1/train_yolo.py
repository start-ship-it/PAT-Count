from ultralytics import YOLO
import torch


def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")

    print("\nLoading YOLO26n pretrained weights...")
    model = YOLO("yolo26n.pt")

    print("\nStarting end-to-end fine-tuning on AGAR...")
    results = model.train(
        data="/root/autodl-tmp/yolo26n/AGAR_YOLO_Format/agar_dataset.yaml",
        epochs=100,
        imgsz=1024,
        batch=16,
        device=0,
        workers=8,
        optimizer="auto",
        patience=20,
        project="AGAR_Training",
        name="yolo26n_hybrid_v1",
        save_period=10
    )

    print("\nTraining completed. Best weights saved to AGAR_Training/yolo26n_hybrid_v1/weights/best.pt")


if __name__ == '__main__':
    main()
