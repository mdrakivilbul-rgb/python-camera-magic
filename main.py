
import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Initialize MediaPipe Object Detection (using a simpler approach for demonstration)
# For full object detection, you'd typically use a pre-trained model like YOLO or SSD
# Here, we'll just demonstrate a placeholder for object detection if needed.

def detect_objects(frame):
    # Placeholder for object detection logic
    # In a real application, you'd integrate a model here
    # For now, let's just draw a dummy rectangle as an 'object'
    # cv2.rectangle(frame, (50, 50), (150, 150), (0, 255, 0), 2)
    # cv2.putText(frame, 'Detected Object', (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame

def count_fingers(hand_landmarks, hand_label):
    fingers = []
    # Thumb
    if hand_label == 'Right':
        if hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x < hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else: # Left hand
        if hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x > hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # 4 Fingers (index, middle, ring, pinky)
    for id in range(1, 5):
        if hand_landmarks.landmark[mp_hands.HandLandmark(id*4).value].y < hand_landmarks.landmark[mp_hands.HandLandmark(id*4 - 2).value].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers.count(1)

cap = cv2.VideoCapture(0) # 0 for default camera

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Camera opened successfully. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a natural selfie-view
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame for hand detection
    hand_results = hands.process(rgb_frame)

    # Process the frame for object detection (placeholder)
    frame = detect_objects(frame)

    if hand_results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
            # Get hand label (left/right)
            handedness = hand_results.multi_handedness[hand_idx].classification[0].label

            # Draw hand landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Count fingers
            num_fingers = count_fingers(hand_landmarks, handedness)

            # Display finger count and hand label
            cv2.putText(frame, f'{handedness}: {num_fingers} Fingers', 
                        (10, 30 + hand_idx * 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            
            # Detect individual fingers (example for index finger tip)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x, y = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            cv2.circle(frame, (x, y), 10, (0, 255, 255), -1) # Yellow circle on index finger tip
            cv2.putText(frame, 'Index Finger', (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.imshow('Camera Feed - Hand & Object Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


