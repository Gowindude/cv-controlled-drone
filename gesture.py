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


def count_fingers(landmarks, hand_label, orientation):
    """
    Returns how many fingers are up (0-5).
    landmarks   : list of 21 landmark objects from MediaPipe
    hand_label  : "Left" or "Right"
    orientation : "UP", "DOWN", "LEFT", "RIGHT"
    """
    count = 0

    # --- Thumb ---
    # Compare tip (4) to wrist (0) instead of base (3) — gives a wider
    # threshold so the thumb only counts when genuinely extended outward,
    # not just slightly off to the side
    if orientation in ("UP", "DOWN"):
        if hand_label == "Right":
            # Right hand: thumb extended = tip is clearly left of wrist
            if landmarks[4].x < landmarks[0].x - 0.05:
                count += 1
        else:
            # Left hand: thumb extended = tip is clearly right of wrist
            if landmarks[4].x > landmarks[0].x + 0.05:
                count += 1

    elif orientation in ("LEFT", "RIGHT"):
        # Hand is sideways: thumb extends up or down relative to wrist
        if landmarks[4].y < landmarks[0].y - 0.05:
            count += 1

    # --- Four fingers (index, middle, ring, pinky) ---
    # Unchanged — tip vs PIP joint works reliably for these
    for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]

        if orientation == "UP":
            if tip.y < pip.y:
                count += 1
        elif orientation == "DOWN":
            if tip.y > pip.y:
                count += 1
        elif orientation == "LEFT":
            if tip.x < pip.x:
                count += 1
        elif orientation == "RIGHT":
            if tip.x > pip.x:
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
    Detects if the palm is facing TOWARD the camera or AWAY from it.
    Uses pinky knuckle (17) instead of thumb tip — stays stable regardless
    of what the thumb is doing.
    Returns: "TOWARD" or "AWAY"
    """
    pinky_mcp  = landmarks[17]  # Pinky knuckle — stable side-of-hand marker
    index_mcp  = landmarks[5]   # Index knuckle

    if orientation in ("UP", "DOWN"):
        # Palm toward camera = index knuckle is to the right of pinky knuckle
        # (for right hand in mirrored view)
        if hand_label == "Right":
            return "TOWARD" if index_mcp.x > pinky_mcp.x else "AWAY"
        else:
            return "TOWARD" if index_mcp.x < pinky_mcp.x else "AWAY"

    elif orientation in ("LEFT", "RIGHT"):
        # Hand sideways: palm toward camera = index knuckle is above pinky knuckle
        if hand_label == "Right":
            return "TOWARD" if index_mcp.y < pinky_mcp.y else "AWAY"
        else:
            return "TOWARD" if index_mcp.y > pinky_mcp.y else "AWAY"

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
    num_hands=1,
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
        if latest_result and latest_result.hand_landmarks:
            for i, hand_landmarks in enumerate(latest_result.hand_landmarks):

                # Get hand label ("Left" or "Right")
                hand_label = latest_result.handedness[i][0].display_name

                # Define the 21 connections between landmarks manually
                # Each tuple is (landmark_index_A, landmark_index_B)
                HAND_CONNECTIONS = [
                    (0,1),(1,2),(2,3),(3,4),       # Thumb
                    (0,5),(5,6),(6,7),(7,8),       # Index finger
                    (0,9),(9,10),(10,11),(11,12),  # Middle finger
                    (0,13),(13,14),(14,15),(15,16),# Ring finger
                    (0,17),(17,18),(18,19),(19,20),# Pinky
                    (5,9),(9,13),(13,17)           # Palm knuckle line
                ]

                # Draw the skeleton lines
                h, w, _ = frame.shape
                for a, b in HAND_CONNECTIONS:
                    x1, y1 = int(hand_landmarks[a].x * w), int(hand_landmarks[a].y * h)
                    x2, y2 = int(hand_landmarks[b].x * w), int(hand_landmarks[b].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 200), 2)

                # Draw landmark dots
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)

                orientation  = get_orientation(hand_landmarks)
                finger_count = count_fingers(hand_landmarks, hand_label, orientation)
                palm_facing  = get_palm_facing(hand_landmarks, hand_label, orientation)

                cv2.putText(frame, f"Fingers : {finger_count}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                cv2.putText(frame, f"Pointing: {orientation}",  (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
                cv2.putText(frame, f"Palm    : {palm_facing}",  (10, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 100, 255), 2)

        cv2.imshow("Hand Gesture", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Stop the webcam and free it for other programs to use
cap.release()
# Close all OpenCV display windows
cv2.destroyAllWindows()