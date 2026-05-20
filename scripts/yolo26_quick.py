from ultralytics import YOLO

if __name__ == "__main__":

# Load a COCO-pretrained YOLO26n model
  model = YOLO("yolo26n.pt")

# Train the model on the COCO8 example dataset for 100 epochs
  results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Run inference with the YOLO26n model on the 'bus.jpg' image
  results = model("path/to/bus.jpg")