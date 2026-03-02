import cv2
import numpy as np
import time
from collections import deque

from model_def import build_gesture_model
from gesture_calculator import GestureCalculator


class GestureRecognizer:
    def __init__(self, weights_path='gesture_weights.weights.h5',
                 class_names=None, confidence_threshold=0.9):
        if class_names is None:
            with open('class_names.txt', 'r') as f:
                class_names = [line.strip() for line in f]
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold
        self.img_size = 128

        # rebuild same architecture and load weights
        num_classes = len(self.class_names)
        self.model = build_gesture_model(num_classes)
        self.model.load_weights(weights_path)

    def preprocess_frame(self, frame, roi_coords=None):
        h, w = frame.shape[:2]

        # centered square ROI
        if roi_coords is None:
            box_size = min(w, h) // 2
            x1 = (w - box_size) // 2
            y1 = (h - box_size) // 2
            x2 = x1 + box_size
            y2 = y1 + box_size
        else:
            x1, y1, x2, y2 = roi_coords

        roi = frame[y1:y2, x1:x2]
        roi_h, roi_w = roi.shape[:2]

        scale = min(self.img_size / roi_w, self.img_size / roi_h)
        new_w = int(roi_w * scale)
        new_h = int(roi_h * scale)

        roi_resized = cv2.resize(roi, (new_w, new_h))

        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        top = (self.img_size - new_h) // 2
        left = (self.img_size - new_w) // 2
        canvas[top:top+new_h, left:left+new_w] = roi_resized

        canvas = canvas / 255.0
        batch = np.expand_dims(canvas, axis=0)
        return batch, canvas

    def predict(self, frame):
        batch, _ = self.preprocess_frame(frame)
        preds = self.model.predict(batch, verbose=0)[0]
        conf = float(np.max(preds))
        idx = int(np.argmax(preds))
        name = self.class_names[idx]

        # debug: probabilities
        print({self.class_names[i]: float(p) for i, p in enumerate(preds)})

        if conf >= self.confidence_threshold:
            return name, conf
        return None, conf


class GestureCalculatorSystem:
    def __init__(self, weights_path='gesture_weights.weights.h5',
                 confidence_threshold=0.9):
        with open('class_names.txt', 'r') as f:
            class_names = [line.strip() for line in f]
        self.recognizer = GestureRecognizer(weights_path, class_names,
                                            confidence_threshold)
        self.calculator = GestureCalculator()
        self.prediction_history = deque(maxlen=10)
        self.last_gesture_time = 0
        self.gesture_cooldown = 1.0  # seconds

    def get_stable_prediction(self, frame):
        gesture, conf = self.recognizer.predict(frame)
        if gesture and conf >= self.recognizer.confidence_threshold:
            self.prediction_history.append(gesture)

        if len(self.prediction_history) >= 5:
            counts = {}
            for g in self.prediction_history:
                counts[g] = counts.get(g, 0) + 1
            most_common = max(counts, key=counts.get)
            if counts[most_common] >= 5:
                self.prediction_history.clear()
                return most_common
        return None

    def run(self):
        cap = cv2.VideoCapture(0)
        print("Camera opened?", cap.isOpened())
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\n==============================")
        print("Gesture-controlled calculator")
        print("Show: 0-5, sum, minus, multiplication, division")
        print("Auto-evaluates after: number operator number")
        print("Press 'c' to clear, 'q' to quit")
        print("==============================\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera error")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # same centered square ROI as in preprocess_frame
            box_size = min(w, h) // 2
            x1 = (w - box_size) // 2
            y1 = (h - box_size) // 2
            x2 = x1 + box_size
            y2 = y1 + box_size
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            gesture = self.get_stable_prediction(frame)
            now = time.time()

            if gesture and (now - self.last_gesture_time) > self.gesture_cooldown:
                expr, res = self.calculator.add_gesture(gesture)
                self.last_gesture_time = now
                status = "LOCKED" if self.calculator.locked else "OK"
                print("Added gesture: {:15} -> Expr: {:10} Result: {} [{}]".format(
                    gesture, expr, res, status))

            cv2.putText(frame, "Expression: {}".format(self.calculator.expression),
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)

            if self.calculator.result is not None:
                cv2.putText(frame, "Result: {}".format(self.calculator.result),
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2)

            if self.calculator.locked:
                cv2.putText(frame, "RESULT LOCKED - Press 'c' to clear",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 0, 0), 2)
            elif gesture:
                cv2.putText(frame, "Detected: {}".format(gesture),
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (200, 200, 0), 2)

            cv2.imshow("Gesture calculator", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.calculator.clear()
                self.prediction_history.clear()
                print("Cleared expression and history\n")

        cap.release()
        cv2.destroyAllWindows()
        print("Done")


if __name__ == '__main__':
    system = GestureCalculatorSystem()
    system.run()