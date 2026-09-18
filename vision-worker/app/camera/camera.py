
import cv2
import random


class Camera:
    def __init__(self, camera_id, test_mode=False, video_path=None, loop = False, videos=None):
        self.camera_id = camera_id
        self.test_mode = test_mode
        self.video_path = video_path
        self.loop = loop
        self.videos = videos
        
        if self.test_mode and self.video_path:
            self.capture = cv2.VideoCapture(self.video_path)
        else:
            self.capture = cv2.VideoCapture(self.camera_id)
        if not self.capture.isOpened():
            raise ValueError(f"Camera with ID {camera_id} could not be opened.")

    def get_frame(self):
        ret, frame = self.capture.read()
        if not ret:
            if self.test_mode and self.loop:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to the first frame
                ret, frame = self.capture.read()
                if not ret:
                    raise ValueError("Video finished and could not be reset.")
            else:
                raise ValueError("Could not read frame from camera.")
        return frame

    def end(self):
        self.capture.release()
        cv2.destroyAllWindows()

        