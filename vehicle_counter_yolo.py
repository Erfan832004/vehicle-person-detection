from ultralytics import YOLO
import cv2
model = YOLO("yolov8n.pt")
image_path = r"C:\Users\Lenovo\Pictures\Saved Pictures\خیابان\خیابان-ایران-15.jpg"
img = cv2.imread(image_path)

results = model(img)

car_count = 0
allowed_classes = ["car", "truck", "bus", "motorcycle"]
allowed_class_ids = [i for i, name in model.names.items() if name in allowed_classes]

for result in results:
    if result.boxes is not None:
        for box in result.boxes:
            cls = int(box.cls[0])
            if cls in allowed_class_ids:
                car_count += 1

print("Total vehicles detected:", car_count)

annotated = results[0].plot()
cv2.imshow("Detected Vehicles", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
