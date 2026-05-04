import cv2
import mediapipe as mp
import numpy as np

# Gesture Recognizer classes — used for right hand gestures
# where thumb detection needs to be more accurate
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
GestureRecognizerResult = mp.tasks.vision.GestureRecognizerResult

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


def get_finger_states(landmarks, hand_label, orientation):
    """
    Returns a dictionary of which fingers are extended.
    {"thumb": bool, "index": bool, "middle": bool, "ring": bool, "pinky": bool}
    """
    states = {}
    wrist = landmarks[0]

    # --- Thumb ---
    if orientation in ("UP", "DOWN"):
        if hand_label == "Right":
            states["thumb"] = landmarks[4].x < landmarks[0].x - 0.02
        else:
            states["thumb"] = landmarks[4].x > landmarks[0].x + 0.02
    elif orientation in ("LEFT", "RIGHT"):
        states["thumb"] = abs(landmarks[4].y - landmarks[0].y) > 0.05

    # --- Four fingers using PIP distance method ---
    finger_names = ["index", "middle", "ring", "pinky"]
    FINGER_PIPS_CHECK = [6, 10, 14, 18]
    for name, tip_idx, pip_idx in zip(finger_names, FINGER_TIPS[1:], FINGER_PIPS_CHECK):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        tip_dist = ((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2) ** 0.5
        pip_dist = ((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2) ** 0.5
        states[name] = tip_dist > pip_dist * 1.2

    return states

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

def get_right_hand_gesture(gesture_result):
    """
    Reads the latest gesture recognizer result and returns the
    detected gesture name for the right hand only.
    Maps MediaPipe gesture names to our drone commands.
    Returns None if no matching gesture found.
    """
    if not gesture_result or not gesture_result.gestures:
        return None

    # Check each detected hand in the gesture result
    for i, gestures in enumerate(gesture_result.gestures):
        if not gestures:
            continue

        # Get the hand label for this detection
        hand_label = gesture_result.handedness[i][0].display_name
        # Flip label to match our mirrored frame convention
        hand_label = "Left" if hand_label == "Right" else "Right"

        if hand_label != "Right":
            continue

        # Get the top gesture prediction
        gesture_name = gestures[0].category_name


        # Map MediaPipe gesture names to drone commands
        gesture_map = {
            "Thumb_Up":    "TAKEOFF",
            "ILoveYou":    "DESCEND",   # Rock sign = index + pinky
            "Open_Palm":   "ASCEND",    # Four fingers up
            "Closed_Fist": "RTL_READY", # One fist — need both for RTL
        }

        return gesture_map.get(gesture_name, None)

    return None

def detect_left_hand_command(finger_states, orientation):
    """
    Detects directional commands from the left hand.
    All commands use index + middle fingers extended, other fingers curled.
    The direction is determined by which way the hand is pointing.
    Returns a command string or None if no match.
    """
    # Check that exactly index and middle are extended, others curled
    correct_fingers = (
        finger_states["index"] and
        finger_states["middle"] and
        not finger_states["ring"] and
        not finger_states["pinky"]
    )

    if not correct_fingers:
        return None

    # Map orientation to drone command
    direction_map = {
        "UP":    "FORWARD",
        "DOWN":  "BACKWARD",
        "LEFT":  "MOVE LEFT",
        "RIGHT": "MOVE RIGHT"
    }

    return direction_map.get(orientation, None)

# --- Shared result state ---
# The new API runs detection in a callback on a separate thread,
# so we store the latest result in a variable the main loop can read
latest_result = None

# Separate result store for the gesture recognizer
latest_gesture_result = None

def on_gesture_result(result: GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_gesture_result
    latest_gesture_result = result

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

# Gesture recognizer runs alongside the hand landmarker
# handles right hand gestures where thumb accuracy matters
gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=1,                          # Only right hand needs this model
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=on_gesture_result
)

cap = cv2.VideoCapture(0)  # 0 = default webcam

with HandLandmarker.create_from_options(options) as landmarker, \
     GestureRecognizer.create_from_options(gesture_options) as gesture_recognizer:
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

        # Send frame to gesture recognizer as well
        gesture_recognizer.recognize_async(mp_image, timestamp_ms)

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
                finger_states = get_finger_states(hand_landmarks, hand_label, orientation)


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

                        if tip_dist > pip_dist * 1.2:  # Same threshold as get_finger_states
                            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)   # Red = extended
                        else:
                            cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1)  # White = curled
                    else:
                        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)  # White = non-tip

                # Draw hand label above the wrist
                wrist_x = int(hand_landmarks[0].x * w)
                wrist_y = int(hand_landmarks[0].y * h)

                

                # Left hand: top-left corner
                # Right hand: top-right corner
                if hand_label == "Left":
                    x_pos = 10
                else:
                    x_pos = w - 230

                # Show which fingers are up as T/F for each finger
                states_str = " ".join([k[0].upper() for k, v in finger_states.items() if v])
                cv2.putText(frame, f"Up: {states_str}", (x_pos, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.putText(frame, f"{hand_label} hand",        (x_pos, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                states_str = " ".join([k[0].upper() for k, v in finger_states.items() if v])
                cv2.putText(frame, f"Up: {states_str}", (x_pos, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Pointing: {orientation}",  (x_pos, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                cv2.putText(frame, f"Palm    : {palm_facing}",  (x_pos, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 255), 2)
                # Get right hand drone command from gesture recognizer
                if hand_label == "Right":
                    rh_gesture = get_right_hand_gesture(latest_gesture_result)
                    cv2.putText(frame, f"Command : {rh_gesture}", (x_pos, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                # Get left hand drone command
                if hand_label == "Left":
                    lh_command = detect_left_hand_command(finger_states, orientation)
                    cv2.putText(frame, f"Command : {lh_command}", (x_pos, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Hand Gesture", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Stop the webcam and free it for other programs to use
cap.release()
# Close all OpenCV display windows
cv2.destroyAllWindows()