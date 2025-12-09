"""
Training script for layout detection model
"""
from ultralytics import YOLO
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train layout detection model")

    parser.add_argument("--data", type=str, required=True, help="Path to data YAML file")

    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")

    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")

    parser.add_argument("--img-size", type=int, default=640, help="Image size")

    parser.add_argument("--weights", type=str, default="yolov8m.pt", help="Pre-trained weights")

    parser.add_argument("--device", type=str, default="0", help="Device (0, 1, 2, ... or cpu)")

    args = parser.parse_args()

    # Load model
    model = YOLO(args.weights)

    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.img_size,
        device=args.device,
        project="runs/layout",
        name="train",
        exist_ok=True,
    )

    print("Training complete!")
    print(f"Best model saved to: runs/layout/train/weights/best.pt")


if __name__ == "__main__":
    main()
