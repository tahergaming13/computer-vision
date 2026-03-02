import cv2
import numpy as np
from model_def import build_gesture_model


class GestureRecognizer:
    def __init__(self, weights_path='gesture_weights.weights.h5',
                 class_names=None, confidence_threshold=0.7):
        # Load class names from file if not provided
        if class_names is None:
            with open('class_names.txt', 'r') as f:
                class_names = [line.strip() for line in f]
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold
        self.img_size = 128

        # Rebuild architecture and load weights
        num_classes = len(self.class_names)
        self.model = build_gesture_model(num_classes)
        self.model.load_weights(weights_path)

    def preprocess_frame(self, frame, roi_coords=None):
        h, w = frame.shape[:2]

        if roi_coords is None:
            x1, y1 = 50, 50
            x2, y2 = w - 50, h - 50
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
        preds = self.model.predict(batch, verbose=0)
        conf = float(np.max(preds))
        idx = int(np.argmax(preds))
        name = self.class_names[idx]
        if conf >= self.confidence_threshold:
            return name, conf
        return None, conf


def test_gesture_recognition():
    recognizer = GestureRecognizer()
    cap = cv2.VideoCapture(0)
    print("Camera opened?", cap.isOpened())

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Real-time recognition started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera error")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (50, 50), (w - 50, h - 50), (0, 255, 0), 2)
        cv2.putText(frame, "Put hand in green box", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        gesture, conf = recognizer.predict(frame)

        if gesture:
            color = (0, 255, 0)
            cv2.putText(frame, f"Gesture: {gesture}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            color = (0, 0, 255)
            cv2.putText(frame, "Gesture: uncertain", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.putText(frame, f"Conf: {conf*100:.1f}%", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Gesture test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("End")


if __name__ == '__main__':
    test_gesture_recognition()
