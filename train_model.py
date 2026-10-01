from ultralytics import YOLO
import torch

def train_maratha_classifier():
    # 1. Load the pre-trained 'small' classification model
    # 's' stands for small. It has 5.09 million parameters.
    model = YOLO("yolov8s-cls.pt")

    # Check if GPU is available, otherwise use CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device.upper()}")

    # 2. Train the model using the exact parameters from your original project
    results = model.train(
        data="yolo_dataset",     # The new folder we just created
        epochs=1,                # We are setting this to 1 just to test the code
        imgsz=512,               # Scaling images to 512x512 pixels
        batch=32,                # Processing 32 images at a time
        optimizer="AdamW",       # The optimization algorithm
        lr0=0.001,               # Initial learning rate
        plots=True,              # Generates training graphs
        device=device
    )
    
    print("Training complete! Check the 'runs/classify' folder for results.")

if __name__ == "__main__":
    train_maratha_classifier() 