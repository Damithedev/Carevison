from ultralytics import YOLO
import cv2

class Detector:
    def __init__(self):
        self.model = YOLO("yolov8n-pose.pt")  # Load a pretrained YOLOv8n model
        


    def detect(self, frame):
        results = self.model.track(
    frame,
    persist=True,
    tracker="bytetrack.yaml",
    imgsz=480,
    verbose=False
) # Run YOLO on the frame, filtering for class 0 (person)
        return results[0]  # Return the first result for simplicity

    def stream(self, frame):
        result = self.detect(frame)
        annotated_frame = result.plot()
        cv2.imshow("YOLO Detection", annotated_frame)

    def get_keypoints(self, result):

        if result.keypoints is None:
            print("No keypoints detected.")
            return None

        keypoints = result.keypoints.xy.cpu().numpy()

        if keypoints.size == 0:
            return None



        return keypoints

    def get_track_ids(self, result):
        if result.boxes.id is not None:
            return result.boxes.id.int().cpu().numpy()  # Convert to numpy array
        else:
            return []