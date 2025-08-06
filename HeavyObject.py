import cv2 
import torch
import itertools
from ultralytics import YOLO 
import numpy as np 

model = YOLO("yolo11m.pt")
img = cv2.imread("/Users/pranitbhansali/Downloads/people_suitcase.mp4")

PERSON_CLASS = 0
HEAVY_OBJECT_CLASSES = [24, 26, 28, 56, 57, 60, 62, 63, 68, 69, 72]
AREA_RATIO = 0.28

def get_intersection(box1, box2):
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2

    xi1, yi1 = max(x1, x1_p), max(y1, y1_p)
    xi2, yi2 = min(x2, x2_p), min(y2, y2_p)
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    intersection = inter_width * inter_height
    return intersection 

def get_area_ratio(box1, box2):
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2

    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2_p - x1_p) * (y2_p - y1_p)

    area1 = np.abs(area1)
    area2 = np.abs(area2)

    if area1 <= 0 or area2 <= 0:
        return 0
    ratio = area1/area2

    return ratio

def associate_person_with_heavy_object(person_boxes, object_boxes, area_ratio):
    associated_persons_idx = []
    for i, person in enumerate(person_boxes):
        for object in object_boxes:
            if get_intersection(object, person) and get_area_ratio(object, person) >= area_ratio:
                associated_persons_idx.append(i)
    return associated_persons_idx

res = model.predict(img, classes=list(itertools.chain(HEAVY_OBJECT_CLASSES, [PERSON_CLASS])))[0]
device = res.boxes.cls.device

person_boxes = res.boxes.xyxy[res.boxes.cls == PERSON_CLASS]
heavy_object_boxes = res.boxes.xyxy[torch.isin(res.boxes.cls, torch.tensor(HEAVY_OBJECT_CLASSES, device=device))]

person_boxes_np = person_boxes.cpu().numpy().astype(np.int32)
heavy_object_boxes_np = heavy_object_boxes.cpu().numpy().astype(np.int32)

associated_person_idx = associate_person_with_heavy_object(person_boxes_np, heavy_object_boxes_np, AREA_RATIO)

for i, box in enumerate(person_boxes_np):
    if i in associated_person_idx:
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
        cv2.putText(img, "person with heavy object", (box[0]-10, box[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
    else: 
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 3)
        cv2.putText(img, "person", (box[0]-10, box[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)
    
for box in heavy_object_boxes_np:
    cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 3)
    cv2.putText(img, "heavy object", (box[0]-10, box[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 3)


cv2.imwrite("/Users/pranitbhansali/Documents/Work_LensCorp/AbandonnedObjectDetection/PyToGO_AOD/AOD/live_video_output/out.png", img)