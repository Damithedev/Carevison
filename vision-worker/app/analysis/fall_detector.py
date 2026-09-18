class FallDetector:

    def __init__(self):
        self.angle_change_threshold = 5
        self.fall_angle_threshold = 30
        self.movement_threshold = 15

        # Bounding-box movement considered stationary
        self.stationary_box_threshold = 10

        # ~2 seconds at 9 processing FPS
        self.stationary_frames = 18

    def check_fall(self, history):

        if len(history) < 5:
            return False

        recent_frames = list(history)[-5:]

        # ==========================================
        # 1. BODY ANGLE
        # ==========================================

        angles = [
            frame["angle"]
            for frame in recent_frames
            if frame.get("angle") is not None
        ]

        if len(angles) < 3:
            return False

        starting_angle = angles[0]
        current_angle = angles[-1]

        angle_increase = current_angle - starting_angle

        significant_angle_change = angle_increase >= 10
        horizontal = current_angle >= self.fall_angle_threshold

        # ==========================================
        # 2. RAPID ANGLE CHANGE
        # ==========================================

        angle_changes = [
            frame["angle_change"]
            for frame in recent_frames
            if frame.get("angle_change") is not None
        ]

        rapid_change = any(
            change >= self.angle_change_threshold
            for change in angle_changes
        )

        # ==========================================
        # 3. SIGNIFICANT MOVEMENT
        # ==========================================

        movements = [
            frame["hip_movement"]
            for frame in recent_frames
            if frame.get("hip_movement") is not None
        ]

        significant_movement = any(
            movement >= self.movement_threshold
            for movement in movements
        )

        # ==========================================
        # DEBUG - INITIAL CONDITIONS
        # ==========================================

        print(
            f"\r"
            f"ANGLE: {'✓' if significant_angle_change else '✗'} "
            f"({angle_increase:.1f}) | "

            f"HORIZONTAL: {'✓' if horizontal else '✗'} "
            f"({current_angle:.1f}) | "

            f"RAPID: {'✓' if rapid_change else '✗'} | "

            f"MOVEMENT: {'✓' if significant_movement else '✗'}",
            end="",
            flush=True
        )

        # ==========================================
        # INITIAL FALL CONDITIONS
        # ==========================================

        initial_fall_conditions = (
            significant_angle_change
            and rapid_change
            and horizontal
            and significant_movement
        )
        
        # ------------------------------------------
        # If initial conditions fail, stop here
        # ------------------------------------------

        if initial_fall_conditions:
            return True

        # ==========================================
        # INITIAL FALL DETECTED
        # NOW CHECK STATIONARY
        # ==========================================

        # if len(history) < self.stationary_frames:
        #     return False

        # last_frames = list(history)[-self.stationary_frames:]

        # box_changes = [
        #     frame["box_change"]
        #     for frame in last_frames
        #     if frame.get("box_change") is not None
        # ]

        # if len(box_changes) < self.stationary_frames:
        #     return False

        # # ==========================================
        # # STATIONARY CHECK
        # # ==========================================

        # stationary = all(
        #     change <= self.stationary_box_threshold
        #     for change in box_changes
        # )

        # # How many stationary frames?
        # stationary_count = sum(
        #     change <= self.stationary_box_threshold
        #     for change in box_changes
        # )

        # # ==========================================
        # # STATIONARY DEBUG
        # # ==========================================

        # print(
        #     f"\r"
        #     f"ANGLE: ✓ | "
        #     f"HORIZONTAL: ✓ | "
        #     f"RAPID: ✓ | "
        #     f"MOVEMENT: ✓ | "
        #     f"STATIONARY: "
        #     f"{stationary_count}/{self.stationary_frames}",
        #     end="",
        #     flush=True
        # )

        # # ==========================================
        # # FALL CONFIRMED
        # # ==========================================

        # if stationary:

        #     print(
        #         f"\n🚨 FALL DETECTED! "
        #         f"Stationary for {self.stationary_frames} frames"
        #     )

        #     return True

        return False