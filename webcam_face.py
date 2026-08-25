import cv2
import torch
import numpy as np
from models.experimental import attempt_load
from utils.general import non_max_suppression_face, scale_coords
from utils.datasets import letterbox

device = torch.device('cpu')
weights = 'weights/yolov5n-face.pt'
img_size = 640
conf_thres = 0.4
iou_thres = 0.5
FOCUS_THRESHOLD = 60

mode = 'face'
eye_select = 'auto'
af_active = False

model = attempt_load(weights, map_location=device)
model.eval()
cap = cv2.VideoCapture(0)

buttons = [
    ('FACE', 10, 40, 90, 70),
    ('EYE',  100, 40, 170, 70),
    ('AUTO', 190, 40, 260, 70),
    ('LEFT', 270, 40, 340, 70),
    ('RIGHT',350, 40, 430, 70),
    ('AF',   440, 40, 500, 70),
]

def on_mouse(event, x, y, flags, param):
    global mode, eye_select, af_active
    if event == cv2.EVENT_LBUTTONDOWN:
        for label, bx1, by1, bx2, by2 in buttons:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                if label == 'FACE':
                    mode = 'face'
                elif label == 'EYE':
                    mode = 'eye'
                elif label == 'AUTO':
                    eye_select = 'auto'
                elif label == 'LEFT':
                    eye_select = 'left'
                elif label == 'RIGHT':
                    eye_select = 'right'
                elif label == 'AF':
                    af_active = True
    elif event == cv2.EVENT_LBUTTONUP:
        af_active = False

cv2.namedWindow('AF Tracking')
cv2.setMouseCallback('AF Tracking', on_mouse)

def scale_landmarks(coords, img1_shape, img0_shape):
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    coords[:, [0, 2, 4, 6, 8]] -= pad[0]
    coords[:, [1, 3, 5, 7, 9]] -= pad[1]
    coords[:, :10] /= gain
    coords[:, 0:10:2] = coords[:, 0:10:2].clip(0, img0_shape[1])
    coords[:, 1:10:2] = coords[:, 1:10:2].clip(0, img0_shape[0])
    return coords

def draw_dashed_rect(img, pt1, pt2, color, thickness=1, dash=6):
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)

def sharpness(gray_roi):
    if gray_roi.size == 0:
        return 0
    return cv2.Laplacian(gray_roi, cv2.CV_64F).var()

def pick_eye(eye_a, eye_b, nose):
    da = np.hypot(eye_a[0] - nose[0], eye_a[1] - nose[1])
    db = np.hypot(eye_b[0] - nose[0], eye_b[1] - nose[1])
    return eye_a if da > db else eye_b

def draw_buttons(img):
    for label, bx1, by1, bx2, by2 in buttons:
        active = (label == mode.upper()) or (label == eye_select.upper()) or (label == 'AF' and af_active)
        color = (0, 255, 0) if active else (120, 120, 120)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 1)
        cv2.putText(img, label, (bx1 + 5, by1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img0 = frame.copy()
    gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    img = letterbox(img0, new_shape=img_size)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1).copy()
    img = torch.from_numpy(img).to(device).float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    with torch.no_grad():
        pred = model(img)[0]
    pred = non_max_suppression_face(pred, conf_thres, iou_thres)

    for det in pred:
        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
            det[:, 5:15] = scale_landmarks(det[:, 5:15], img.shape[2:], img0.shape)

            for row in det:
                row = row.tolist()
                x1, y1, x2, y2 = map(int, row[:4])
                conf = row[4]
                lm = row[5:15]
                eye1 = (lm[0], lm[1])
                eye2 = (lm[2], lm[3])
                nose = (lm[4], lm[5])

                if mode == 'face':
                    roi = gray[max(y1,0):max(y2,0), max(x1,0):max(x2,0)]
                    in_focus = af_active and sharpness(roi) > FOCUS_THRESHOLD

                    if in_focus:
                        cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    else:
                        draw_dashed_rect(img0, (x1, y1), (x2, y2), (255, 255, 255), 1)

                    cv2.putText(img0, f'{conf:.2f}', (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0) if in_focus else (255, 255, 255), 1)

                elif mode == 'eye':
                    if eye_select == 'auto':
                        target = pick_eye(eye1, eye2, nose)
                    elif eye_select == 'left':
                        target = eye1 if eye1[0] < eye2[0] else eye2
                    else:
                        target = eye1 if eye1[0] > eye2[0] else eye2

                    ex, ey = int(target[0]), int(target[1])
                    box_w = max(int((x2 - x1) * 0.12), 10)
                    rx1, ry1 = max(ex - box_w, 0), max(ey - box_w, 0)
                    rx2, ry2 = min(ex + box_w, img0.shape[1]), min(ey + box_w, img0.shape[0])

                    roi = gray[ry1:ry2, rx1:rx2]
                    in_focus = af_active and sharpness(roi) > FOCUS_THRESHOLD

                    if in_focus:
                        cv2.rectangle(img0, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)
                    else:
                        draw_dashed_rect(img0, (rx1, ry1), (rx2, ry2), (255, 255, 255), 1)

    draw_buttons(img0)
    cv2.imshow('AF Tracking', img0)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()