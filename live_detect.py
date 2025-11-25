import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("Weigths.keras")

# MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Label list (CHANGE if your model uses different actions)
actions = ["action1", "action2", "action3"]

def extract_keypoints(results):
    keypoints = []
    if results.pose_landmarks:
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        keypoints = [0] * (33 * 4)
    return np.array(keypoints).reshape(1, -1)

# Webcam
cap = cv2.VideoCapture(0)

print("🎥 Starting webcam... Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)

    # Extract + predict
    keypoints = extract_keypoints(results)
    prediction = model.predict(keypoints, verbose=0)
    predicted_label = actions[np.argmax(prediction)]

    # Display prediction text
    cv2.putText(frame, f"Action: {predicted_label}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # Draw pose skeleton
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Live Action Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
