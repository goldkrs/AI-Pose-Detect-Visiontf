import cv2
import numpy as np
from ultralytics import YOLO


class YOLOPoseEstimator:
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10

    def __init__(self, model_path="yolov8n-pose.pt", imgsz=320, conf=0.5):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.last_result = None

    def process(self, image):
        results = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, verbose=False)
        self.last_result = results[0] if results else None
        return self.last_result

    def get_landmarks(self, image):
        result = self.process(image)
        if result is None or result.keypoints is None or result.keypoints.xy is None:
            return None

        keypoints_xy = result.keypoints.xy.cpu().numpy()
        if keypoints_xy.size == 0:
            return None

        person_index = self._select_person(result, keypoints_xy)
        height, width = image.shape[:2]
        points = keypoints_xy[person_index]

        return {
            "left_shoulder": self._normalize_point(points[self.LEFT_SHOULDER], width, height),
            "right_shoulder": self._normalize_point(points[self.RIGHT_SHOULDER], width, height),
            "left_elbow": self._normalize_point(points[self.LEFT_ELBOW], width, height),
            "right_elbow": self._normalize_point(points[self.RIGHT_ELBOW], width, height),
            "left_wrist": self._normalize_point(points[self.LEFT_WRIST], width, height),
            "right_wrist": self._normalize_point(points[self.RIGHT_WRIST], width, height),
        }

    def draw_landmarks(self, image):
        if self.last_result is None:
            return image

        plotted = self.last_result.plot()
        image[:] = plotted
        return image

    def _select_person(self, result, keypoints_xy):
        if result.boxes is None or result.boxes.xyxy is None or len(result.boxes.xyxy) == 0:
            return 0

        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        if len(areas) != len(keypoints_xy):
            return 0

        return int(np.argmax(areas))

    @staticmethod
    def _normalize_point(point, width, height):
        return [float(point[0]) / width, float(point[1]) / height]
