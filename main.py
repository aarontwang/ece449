from ultralytics import YOLO

model = YOLO("yolov8s.pt")  # initialize model

results = model(["bus.jpg", "zidane.jpg"]) 

for i, result in enumerate(results):
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    result.save(filename="result_{}.jpg".format(i))  # save to disk