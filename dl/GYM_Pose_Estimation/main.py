import time
import threading

import cv2
import numpy as np

from modules.angle_calculation import calculate_angle
from modules.llm_feedback import get_posture_feedback, load_feedback_model, wrap_feedback
from modules.text_to_speech import speak
from modules.yolo_pose import YOLOPoseEstimator

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("Error: Camera not found.")
        return

    pose_estimator = YOLOPoseEstimator(model_path="yolov8n-pose.pt", imgsz=320, conf=0.5)
    load_feedback_model()
    bad_posture_active = False
    last_posture_state = "good"
    cached_feedback = ""
    angle_buffer_right = []
    angle_buffer_left = []
    buffer_size = 5
    previous_frame_time = time.perf_counter()
    feedback_lock = threading.Lock()

    def request_feedback(angle, stage):
        nonlocal cached_feedback
        feedback_text = get_posture_feedback(angle, stage)
        with feedback_lock:
            cached_feedback = feedback_text

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = frame.copy()

        try:
            landmarks = pose_estimator.get_landmarks(image)
            pose_estimator.draw_landmarks(image)

            if landmarks:
                left_shoulder = landmarks["left_shoulder"]
                left_elbow = landmarks["left_elbow"]
                left_wrist = landmarks["left_wrist"]
                left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)

                right_shoulder = landmarks["right_shoulder"]
                right_elbow = landmarks["right_elbow"]
                right_wrist = landmarks["right_wrist"]
                right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

                # Keep short rolling histories for each elbow angle so the median
                # can smooth noisy YOLO keypoints while staying responsive.
                angle_buffer_right.append(right_elbow_angle)
                if len(angle_buffer_right) > buffer_size:
                    angle_buffer_right.pop(0)
                smoothed_right_elbow_angle = float(np.median(angle_buffer_right))

                angle_buffer_left.append(left_elbow_angle)
                if len(angle_buffer_left) > buffer_size:
                    angle_buffer_left.pop(0)
                smoothed_left_elbow_angle = float(np.median(angle_buffer_left))

                frame_height, frame_width = image.shape[:2]
                cv2.putText(image, f"Left Elbow Angle: {smoothed_left_elbow_angle:.2f}",
                            tuple(np.multiply(left_elbow, [frame_width, frame_height]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(image, f"Right Elbow Angle: {smoothed_right_elbow_angle:.2f}",
                            tuple(np.multiply(right_elbow, [frame_width, frame_height]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                bad_posture_reasons = []

                # Arm control rule: overly open elbows usually indicate the curl
                # is being swung or not controlled through the full range.
                if smoothed_left_elbow_angle > 140:
                    bad_posture_reasons.append("Left arm not controlled")
                if smoothed_right_elbow_angle > 140:
                    bad_posture_reasons.append("Right arm not controlled")

                # Arm symmetry rule: large left/right angle differences suggest
                # imbalance and uneven loading during the movement.
                angle_difference = abs(smoothed_left_elbow_angle - smoothed_right_elbow_angle)
                if angle_difference > 30:
                    bad_posture_reasons.append("Arm imbalance detected")

                # Shoulder alignment rule: shoulders should stay roughly level
                # instead of tilting while performing the exercise.
                shoulder_difference = abs(left_shoulder[1] - right_shoulder[1])
                if shoulder_difference > 0.05:
                    bad_posture_reasons.append("Shoulders not level")

                current_posture_state = "bad" if bad_posture_reasons else "good"

                for index, reason in enumerate(bad_posture_reasons):
                    cv2.putText(image, reason, (10, 165 + (index * 30)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

                if current_posture_state == "bad" and not bad_posture_active:
                    speak("Bad posture detected")
                    bad_posture_active = True

                if current_posture_state == "good" and bad_posture_active:
                    bad_posture_active = False

                if last_posture_state == "good" and current_posture_state == "bad":
                    strongest_angle = max(smoothed_left_elbow_angle, smoothed_right_elbow_angle)
                    strongest_issue = bad_posture_reasons[0]
                    with feedback_lock:
                        cached_feedback = "Generating feedback..."

                    feedback_thread = threading.Thread(
                        target=request_feedback,
                        args=(strongest_angle, f"full body - {strongest_issue}"),
                        daemon=True,
                    )
                    feedback_thread.start()

                if current_posture_state == "good":
                    with feedback_lock:
                        cached_feedback = ""

                last_posture_state = current_posture_state

        except Exception as e:
            print(f"Error processing frame: {e}")

        current_frame_time = time.perf_counter()
        elapsed = current_frame_time - previous_frame_time
        previous_frame_time = current_frame_time
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        with feedback_lock:
            feedback_lines = wrap_feedback(cached_feedback)

        for index, line in enumerate(feedback_lines):
            cv2.putText(image, line, (10, 115 + (index * 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(image, f"FPS: {fps:.2f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('YOLOv8 Pose Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
