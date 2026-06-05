from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")   # Şimdilik hazır model

happy_path = "dataset_all/Happy"

for img_name in os.listdir(happy_path):
    img_path = os.path.join(happy_path, img_name)

    img = cv2.imread(img_path)
    if img is None:
        print("Okunamadı, atlanıyor:", img_path)
        continue

    # SADECE PERSON (class 0) ve sessiz çalışma:
    results = model(img, classes=[0], verbose=False)

    person_count = 0
    for box in results[0].boxes:
        cls_id = int(box.cls[0].item())
        if cls_id == 0:
            person_count += 1

    print(f"{img_name} -> Kişi sayısı: {person_count}")

print("Tamamlandı.")
