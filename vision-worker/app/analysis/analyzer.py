import numpy as np


class Analyze:

    # YOLOv8 Pose keypoint indexes
    NOSE = 0

    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6

    LEFT_HIP = 11
    RIGHT_HIP = 12

    LEFT_KNEE = 13
    RIGHT_KNEE = 14

    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    def __init__(self):
        pass

    def get_hip_center(self, keypoints):
        left_hip = keypoints[self.LEFT_HIP]
        right_hip = keypoints[self.RIGHT_HIP]
        if np.all(left_hip == 0) or np.all(right_hip == 0):
            return None
        hip_center = (left_hip + right_hip) / 2
        return hip_center

    def get_hip_y(self, keypoints):
        hip_center = self.get_hip_center(keypoints)
        if hip_center is None:
            return None
        return hip_center[1]

    def get_shoulder_center(self, keypoints):
        left_shoulder = keypoints[self.LEFT_SHOULDER]
        right_shoulder = keypoints[self.RIGHT_SHOULDER]
        if np.all(left_shoulder == 0) or np.all(right_shoulder == 0):
            return None
        shoulder_center = (left_shoulder + right_shoulder) / 2
        return shoulder_center

    def get_torso_length(self, keypoints):
        """Shoulder-to-hip distance for this frame. Used to normalize
        movement thresholds so they hold up regardless of how far the
        person is from the camera (a person close to the lens will show
        much bigger raw pixel movement than the same fall far away)."""
        shoulder_center = self.get_shoulder_center(keypoints)
        hip_center = self.get_hip_center(keypoints)
        if shoulder_center is None or hip_center is None:
            return None
        return np.linalg.norm(hip_center - shoulder_center)

    def get_angle_change(self, previous_angle, current_angle):
        if previous_angle is None or current_angle is None:
            return None
        return current_angle - previous_angle

    def get_body_angle(self, keypoints):
        shoulder_center = self.get_shoulder_center(keypoints)
        hip_center = self.get_hip_center(keypoints)

        if shoulder_center is None or hip_center is None:
            return None

        dx = hip_center[0] - shoulder_center[0]
        dy = hip_center[1] - shoulder_center[1]

        # abs() is intentional: we only care about how far from vertical
        # the torso is, not which direction it's leaning.
        angle = np.degrees(np.arctan2(abs(dx), abs(dy)))

        return angle

    def get_movement(self, previous_hip, current_hip):
        if previous_hip is None or current_hip is None:
            return None
        movement = np.linalg.norm(current_hip - previous_hip)
        return movement

    def get_bounding_box(self, result, index):
        if result.boxes is None:
            return None

        boxes = result.boxes.xyxy.cpu().numpy()

        if index >= len(boxes):
            return None

        return boxes[index]


    def get_bounding_box_change(self, previous_box, current_box):
        if previous_box is None or current_box is None:
            return None

        previous_box = np.array(previous_box)
        current_box = np.array(current_box)

        # x1, y1, x2, y2 movement
        change = np.linalg.norm(current_box - previous_box)

        return change