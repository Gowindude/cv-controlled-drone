import cv2
import mediapipe as mp
import numpy as np

# --- New MediaPipe API classes ---
# These replace the old mp.solutions.hands approach
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# Which landmark index is the TIP of each finger?
# Thumb=4, Index=8, Middle=12, Ring=16, Pinky=20
FINGER_TIPS = [4, 8, 12, 16, 20]

# Which landmark is the second knuckle (PIP joint) of each finger?
# Used to check if the finger is curled or extended
# Thumb uses index 3 instead (its anatomy is different)
FINGER_PIPS = [3, 6, 10, 14, 18]

# The 21 connections between landmarks that form the hand skeleton
# Each tuple is (landmark_index_A, landmark_index_B)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # Thumb
    (0,5),(5,6),(6,7),(7,8),        # Index finger
    (0,9),(9,10),(10,11),(11,12),   # Middle finger
    (0,13),(13,14),(14,15),(15,16), # Ring finger
    (0,17),(17,18),(18,19),(19,20), # Pinky
    (5,9),(9,13),(13,17)            # Palm knuckle line
]


def count_fingers(landmarks, hand_label, orientation):
    """
    Returns how many fingers are up (0-5).
    Uses distance from wrist to tip vs wrist to knuckle — works in any orientation.
    If tip is farther from wrist than knuckle, the finger is extended.
    """
    count = 0
    wrist = landmarks[0]

    # --- Thumb ---
    if orientation in ("UP", "DOWN"):
        if hand_label == "Right":
            if landmarks[4].x < landmarks[0].x - 0.02:
                count += 1
        else:
            if landmarks[4].x > landmarks[0].x + 0.02:
                count += 1
    elif orientation in ("LEFT", "RIGHT"):
        if abs(landmarks[4].y - landmarks[0].y) > 0.05:
            count += 1

    # --- Four fingers ---
    # Distance from wrist to tip vs wrist to knuckle (MCP, the base joint)
    # MCP joints are landmarks 5, 9, 13, 17
    # PIP joints (middle knuckle) — landmark 6, 10, 14, 18
    # Using PIP instead of MCP gives a bigger gap between extended and curled
    FINGER_PIPS_CHECK = [6, 10, 14, 18]
    for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS_CHECK):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]

        tip_dist = ((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2) ** 0.5
        pip_dist = ((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2) ** 0.5

        if tip_dist > pip_dist * 1.3: #threshold to determine if finger is extended
            count += 1

    return count

def get_orientation(landmarks):
    """
    Determines which direction the fingers are pointing.
    Uses the vector from wrist (0) to middle finger tip (12).
    Returns: "UP", "DOWN", "LEFT", or "RIGHT"
    """
    wrist = landmarks[0]
    tip   = landmarks[12]  # Middle finger tip

    dx = tip.x - wrist.x  # Positive = tip is to the right of wrist
    dy = tip.y - wrist.y  # Positive = tip is BELOW wrist (Y increases downward)

    # Whichever axis has the larger absolute movement is the dominant direction
    if abs(dy) > abs(dx):
        return "UP" if dy < 0 else "DOWN"
    else:
        return "LEFT" if dx < 0 else "RIGHT"

def get_palm_facing(landmarks, hand_label, orientation):
    """
    Detects if the palm is facing TOWARD the camera or AWAY.
    The index/pinky knuckle relationship flips depending on orientation,
    so each direction needs its own comparison.
    """
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    if orientation == "UP":
        if hand_label == "Right":
            return "TOWARD" if index_mcp.x < pinky_mcp.x else "AWAY"
        else:
            return "TOWARD" if index_mcp.x > pinky_mcp.x else "AWAY"

    elif orientation == "DOWN":
        if hand_label == "Right":
            return "TOWARD" if index_mcp.x > pinky_mcp.x else "AWAY"
        else:
            return "TOWARD" if index_mcp.x < pinky_mcp.x else "AWAY"

    elif orientation == "RIGHT":
        # Index knuckle above pinky = palm toward (right hand)
        if hand_label == "Right":
            return "TOWARD" if index_mcp.y < pinky_mcp.y else "AWAY"
        else:
            return "TOWARD" if index_mcp.y > pinky_mcp.y else "AWAY"

    elif orientation == "LEFT":
        # Flipped horizontally — relationship inverts
        if hand_label == "Right":
            return "TOWARD" if index_mcp.y > pinky_mcp.y else "AWAY"
        else:
            return "TOWARD" if index_mcp.y < pinky_mcp.y else "AWAY"

    return "UNKNOWN"

# --- Shared result state ---
# The new API runs detection in a callback on a separate thread,
# so we store the latest result in a variable the main loop can read
latest_result = None

def on_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result


# --- Build the landmarker ---
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,  # Continuous webcam mode
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=on_result                    # Called automatically each frame
)

cap = cv2.VideoCapture(0)  # 0 = default webcam

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, frame = cap.read()
        if not success:
            break

        # Flip the frame so it acts like a mirror (more natural to use)
        frame = cv2.flip(frame, 1)

        # MediaPipe expects RGB, but OpenCV gives BGR — convert
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Wrap in a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Send frame to landmarker — result comes back via on_result callback
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        landmarker.detect_async(mp_image, timestamp_ms)

        # Draw results if we have them
        if latest_result:
            # Take a local snapshot to avoid race condition between
            # the callback thread updating latest_result mid-loop
            result_snapshot = latest_result

            # Guard against handedness and landmarks going out of sync
            num_hands = min(
                len(result_snapshot.hand_landmarks),
                len(result_snapshot.handedness)
            )

            for i in range(num_hands):
                hand_landmarks = result_snapshot.hand_landmarks[i]

                # Flip label to correct for mirrored frame
                raw_label  = result_snapshot.handedness[i][0].display_name
                hand_label = "Left" if raw_label == "Right" else "Right"

                orientation  = get_orientation(hand_landmarks)
                palm_facing  = get_palm_facing(hand_landmarks, hand_label, orientation)
                finger_count = count_fingers(hand_landmarks, hand_label, orientation)


                # Draw skeleton lines
                h, w, _ = frame.shape
                for a, b in HAND_CONNECTIONS:
                    x1, y1 = int(hand_landmarks[a].x * w), int(hand_landmarks[a].y * h)
                    x2, y2 = int(hand_landmarks[b].x * w), int(hand_landmarks[b].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 200), 2)

                # Draw landmark dots
                # Draw landmark dots — color TIPs red if finger is counted as extended
                for lm_idx, lm in enumerate(hand_landmarks):
                    cx, cy = int(lm.x * w), int(lm.y * h)

                    # Check if this landmark is a fingertip that is currently extended
                    wrist = hand_landmarks[0]
                    # Thumb tip visual cue (landmark 4) — separate logic from other fingers
                    if lm_idx == 4:
                        thumb_extended = False
                        if palm_facing == "TOWARD":
                            if orientation in ("UP", "DOWN"):
                                if (hand_label == "Right" and lm.x < wrist.x - 0.02) or \
                                (hand_label == "Left"  and lm.x > wrist.x + 0.02):
                                    thumb_extended = True
                            elif orientation in ("LEFT", "RIGHT"):
                                if abs(lm.y - wrist.y) > 0.05:
                                    thumb_extended = True
                        color = (0, 0, 255) if thumb_extended else (255, 255, 255)
                        cv2.circle(frame, (cx, cy), 8, color, -1)
                        continue  # Skip the rest of the loop for this landmark

                    if lm_idx in FINGER_TIPS[1:]:  # Index, middle, ring, pinky tips only
                        pip_idx = FINGER_PIPS[FINGER_TIPS.index(lm_idx)]  # Match tip to its PIP
                        pip = hand_landmarks[pip_idx]

                        tip_dist = ((lm.x - wrist.x) ** 2 + (lm.y - wrist.y) ** 2) ** 0.5
                        pip_dist = ((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2) ** 0.5

                        if tip_dist > pip_dist * 1.2:  # Same threshold as count_fingers
                            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)   # Red = extended
                        else:
                            cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1)  # White = curled
                    else:
                        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)  # White = non-tip

                # Draw hand label above the wrist
                wrist_x = int(hand_landmarks[0].x * w)
                wrist_y = int(hand_landmarks[0].y * h)
                cv2.putText(frame, hand_label, (wrist_x - 20, wrist_y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # Left hand: top-left corner
                # Right hand: top-right corner
                if hand_label == "Left":
                    x_pos = 10
                else:
                    x_pos = w - 230

                cv2.putText(frame, f"{hand_label} hand",        (x_pos, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"Fingers : {finger_count}", (x_pos, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Pointing: {orientation}",  (x_pos, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                cv2.putText(frame, f"Palm    : {palm_facing}",  (x_pos, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 255), 2)

        cv2.imshow("Hand Gesture", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Stop the webcam and free it for other programs to use
cap.release()
# Close all OpenCV display windows
cv2.destroyAllWindows()