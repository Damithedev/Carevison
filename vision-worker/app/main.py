import cv2
import sys
import os
import time

from collections import deque

from camera.camera import Camera
from detection.detector import Detector
from analysis.analyzer import Analyze
from analysis.fall_detector import FallDetector




detector = Detector()
analyzer = Analyze()
fall_detector = FallDetector()
video_path = r"vision-worker/videos/Trimmed_Fall2_Cam4.avi"

camera = Camera(camera_id=0)

history = {}

ALERT_DURATION = 3

# Timestamp until which the alert remains visible
fall_alert_until = 0

# Person who triggered the latest alert
last_fall_id = None

# Prevent the same detection from repeatedly
# resetting the 3-second timer
alerted_tracks = set()


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    # --------------------------------------
    # GET FRAME
    # --------------------------------------

    frame = camera.get_frame()

    if frame is None:
        print("Could not get frame")
        break


    # --------------------------------------
    # YOLO DETECTION
    # --------------------------------------

   

    result = detector.detect(frame)

    keypoints = detector.get_keypoints(result)
    track_ids = detector.get_track_ids(result)


    # ==========================================
    # PROCESS PEOPLE
    # ==========================================

    if keypoints is not None:

        for i, person_keypoints in enumerate(keypoints):

            # Get tracking ID
            track_id = (
                track_ids[i]
                if i < len(track_ids)
                else None
            )

            # Skip if there is no tracking ID
            if track_id is None:
                continue


            # --------------------------------------
            # CREATE HISTORY
            # --------------------------------------

            if track_id not in history:

                history[track_id] = deque(
                    maxlen=30
                )


            # ======================================
            # CURRENT FRAME
            # ======================================

            current_box = analyzer.get_bounding_box(
                result,
                i
            )

            current_angle = analyzer.get_body_angle(
                person_keypoints
            )

            current_hip = analyzer.get_hip_center(
                person_keypoints
            )


            # ======================================
            # PREVIOUS FRAME
            # ======================================

            if len(history[track_id]) > 0:

                previous_data = history[track_id][-1]

                previous_angle = previous_data["angle"]
                previous_hip = previous_data["hip"]
                previous_box = previous_data["box"]


                # Calculate hip movement
                hip_movement = analyzer.get_movement(
                    previous_hip,
                    current_hip
                )


                # Calculate angle change
                angle_change = analyzer.get_angle_change(
                    previous_angle,
                    current_angle
                )


                # Calculate bounding box change
                box_change = analyzer.get_bounding_box_change(
                    previous_box,
                    current_box
                )

            else:

                hip_movement = None
                angle_change = None
                box_change = None


            # ======================================
            # SAVE FRAME DATA
            # ======================================

            history[track_id].append({

                "angle": current_angle,

                "hip": current_hip,

                "box": current_box,

                "angle_change": angle_change,

                "hip_movement": hip_movement,

                "box_change": box_change,

            })


            # ======================================
            # FALL DETECTION
            # ======================================

            fall_detected = fall_detector.check_fall(
                history[track_id]
            )


            if fall_detected:

                # Only trigger a new alert if this
                # person has not already triggered one
                if track_id not in alerted_tracks:

                    print(
                        f"🚨 FALL DETECTED - "
                        f"Track ID: {track_id}"
                    )

                    # Start 3-second alert
                    fall_alert_until = (
                        time.time()
                        + ALERT_DURATION
                    )

                    # Store person ID
                    last_fall_id = track_id

                    # Remember this person
                    alerted_tracks.add(track_id)


            else:

                # Allow this person to trigger
                # another alert after the detector
                # returns to normal
                alerted_tracks.discard(track_id)


    # ==========================================
    # YOLO ANNOTATED FRAME
    # ==========================================

    annotated_frame = result.plot()


    # ==========================================
    # CAREVISION STATUS
    # ==========================================

    current_time = time.time()


    if current_time < fall_alert_until:

        # ======================================
        # FALL DETECTED
        # ======================================

        status_text = "FALL DETECTED"


        # Status box dimensions
        box_width = 280
        box_height = 55

        x1 = annotated_frame.shape[1] - box_width - 20
        y1 = 20

        x2 = annotated_frame.shape[1] - 20
        y2 = y1 + box_height


        # Red status box
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            -1
        )


        # Status text
        cv2.putText(
            annotated_frame,
            status_text,
            (x1 + 18, y1 + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # Person ID
        cv2.putText(
            annotated_frame,
            f"Person ID: {last_fall_id}",
            (x1 + 18, y2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )


    else:

        # ======================================
        # NORMAL MONITORING
        # ======================================

        status_text = "MONITORING"


        # Status box dimensions
        box_width = 280
        box_height = 55

        x1 = annotated_frame.shape[1] - box_width - 20
        y1 = 20

        x2 = annotated_frame.shape[1] - 20
        y2 = y1 + box_height


        # Dark status box
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (40, 40, 40),
            -1
        )


        # Status text
        cv2.putText(
            annotated_frame,
            status_text,
            (x1 + 18, y1 + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


    # ==========================================
    # WINDOW
    # ==========================================

    cv2.imshow(
        "CareVision",
        annotated_frame
    )


    # ==========================================
    # QUIT
    # ==========================================

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

cv2.destroyAllWindows()