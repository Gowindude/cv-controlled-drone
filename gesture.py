import cv2
import mediapipe as mp

# --- Setup ---
# MediaPipe Hands gives us the 21 landmarks per hand
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,   # False = treat input as video stream (faster)
    max_num_hands=1,           # Only track one hand to keep things simple
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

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
    hand_label  : "Left" or "Right" (as seen by MediaPipe — mirrored from your view)
    orientation : "UP", "DOWN", "LEFT", "RIGHT"
    """
    count = 0

    # --- Thumb ---
    # The thumb sticks out SIDEWAYS, so we compare X positions.
    # For a right hand in normal (UP) orientation:
    #   thumb tip (4) should be to the LEFT of thumb base (3) when extended
    #   MediaPipe labels are MIRRORED from the camera's perspective,
    #   so "Right" hand in camera view = "Left" in MediaPipe label
    if orientation in ("UP", "DOWN"):
        if hand_label == "Right":
            # Thumb extended = tip is to the left of base (smaller X)
            if landmarks[4].x < landmarks[3].x:
                count += 1
        else:
            if landmarks[4].x > landmarks[3].x:
                count += 1

    elif orientation in ("LEFT", "RIGHT"):
        # When hand is sideways, thumb extends up or down
        # Compare Y instead — tip should be above base (smaller Y) when extended
        if landmarks[4].y < landmarks[3].y:
            count += 1

    # --- Four fingers (index, middle, ring, pinky) ---
    # A finger is "up" if its tip is further along the extension axis
    # than its second joint (PIP).
    for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]

        if orientation == "UP":
            # Fingers point upward: tip.y should be LESS than pip.y
            if tip.y < pip.y:
                count += 1

        elif orientation == "DOWN":
            # Fingers point downward: tip.y should be GREATER than pip.y
            if tip.y > pip.y:
                count += 1

        elif orientation == "LEFT":
            # Fingers point left: tip.x should be LESS than pip.x
            if tip.x < pip.x:
                count += 1

        elif orientation == "RIGHT":
            # Fingers point right: tip.x should be GREATER than pip.x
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
    Uses the position of the thumb relative to the index knuckle.
    Returns: "TOWARD" or "AWAY"
    """
    thumb_tip  = landmarks[4]
    index_mcp  = landmarks[5]  # Index finger knuckle

    if orientation in ("UP", "DOWN"):
        # For a right hand pointing up, if thumb is to the LEFT (smaller x)
        # of the index knuckle, the palm faces the camera.
        if hand_label == "Right":
            return "TOWARD" if thumb_tip.x < index_mcp.x else "AWAY"
        else:
            return "TOWARD" if thumb_tip.x > index_mcp.x else "AWAY"

    elif orientation in ("LEFT", "RIGHT"):
        # For a right hand pointing right, if the thumb is ABOVE (smaller y)
        # the index knuckle, the palm faces the camera.
        if hand_label == "Right":
            return "TOWARD" if thumb_tip.y < index_mcp.y else "AWAY"
        else:
            return "TOWARD" if thumb_tip.y > index_mcp.y else "AWAY"

    return "UNKNOWN"


# --- Main loop ---
cap = cv2.VideoCapture(0)  # 0 = default webcam

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip the frame so it acts like a mirror (more natural to use)
    frame = cv2.flip(frame, 1)

    # MediaPipe expects RGB, but OpenCV gives BGR — convert
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame — this is where MediaPipe finds the hand
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        # Loop over each hand detected (we set max=1, so at most one)
        for hand_landmarks, hand_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            # Draw the skeleton on screen
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get the raw list of 21 landmarks
            lm = hand_landmarks.landmark

            # MediaPipe labels are mirrored — "Right" in MediaPipe = right hand
            # in the MIRRORED image, which is your actual right hand
            hand_label = hand_info.classification[0].label

            orientation  = get_orientation(lm)
            finger_count = count_fingers(lm, hand_label, orientation)
            palm_facing  = get_palm_facing(lm, hand_label, orientation)

            # Display results on screen
            cv2.putText(frame, f"Fingers : {finger_count}",  (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            cv2.putText(frame, f"Pointing: {orientation}",   (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
            cv2.putText(frame, f"Palm    : {palm_facing}",   (10, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 100, 255), 2)

    cv2.imshow("Hand Gesture", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()