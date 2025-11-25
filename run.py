# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # optional: quiet oneDNN info
# import cv2
# import numpy as np
# import mediapipe as mp
# from tensorflow.keras.models import load_model

# # Load your trained model (Weigths.keras)
# model = load_model('Weigths.keras')

# # Actions (must match training order)
# actions = np.array(['good_work', 'peace', 'heart'])

# # Sequence length used during training
# sequence_length = 30
# sequence = []

# # MediaPipe models
# mp_holistic = mp.solutions.holistic
# mp_drawing = mp.solutions.drawing_utils

# def extract_keypoints(results):
#     """
#     Recreate exactly the extraction used in the notebook:
#       - pose: 33 landmarks × (x,y,z,visibility) => 33*4 = 132
#       - face: 468 landmarks × (x,y,z) => 468*3 = 1404
#       - left hand: 21 landmarks × (x,y,z) => 63
#       - right hand: 21 landmarks × (x,y,z) => 63
#     Total = 1662
#     """
#     # Pose: x, y, z, visibility (33*4)
#     if results.pose_landmarks:
#         pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
#     else:
#         pose = np.zeros(33 * 4)

#     # Face: x, y, z for 468 landmarks (468*3)
#     if results.face_landmarks:
#         face = np.array([[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark]).flatten()
#     else:
#         face = np.zeros(468 * 3)

#     # Left hand: 21 landmarks x,y,z (21*3)
#     if results.left_hand_landmarks:
#         lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
#     else:
#         lh = np.zeros(21 * 3)

#     # Right hand: 21 landmarks x,y,z (21*3)
#     if results.right_hand_landmarks:
#         rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()
#     else:
#         rh = np.zeros(21 * 3)

#     return np.concatenate([pose, face, lh, rh])

# # Webcam detection
# cap = cv2.VideoCapture(0)

# with mp_holistic.Holistic(
#     static_image_mode=False,
#     model_complexity=1,
#     smooth_landmarks=True,
#     enable_segmentation=False,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5
# ) as holistic:

#     print("Starting webcam. Press 'q' to quit.")
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             print("Can't receive frame (camera disconnected?). Exiting ...")
#             break

#         # Make detections
#         image, results = None, None
#         # reuse the notebook style function behavior: convert, process, convert back
#         image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         image.flags.writeable = False
#         results = holistic.process(image)
#         image.flags.writeable = True
#         image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

#         # Extract keypoints and append to sequence
#         keypoints = extract_keypoints(results)
#         sequence.append(keypoints)

#         # Keep last `sequence_length` frames
#         if len(sequence) > sequence_length:
#             sequence.pop(0)

#         # When we have full sequence, predict
#         if len(sequence) == sequence_length:
#             # shape should be (1, sequence_length, 1662)
#             input_data = np.expand_dims(sequence, axis=0).astype(np.float32)
#             res = model.predict(input_data, verbose=0)[0]
#             predicted_class = actions[np.argmax(res)]
#             confidence = np.max(res)

#             # Show prediction only if confident
#             if confidence > 0.6:
#                 cv2.putText(image, f'{predicted_class} ({confidence:.2f})',
#                             (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

#         # Draw landmarks on frame (optional)
#         if results.pose_landmarks:
#             mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
#         if results.left_hand_landmarks:
#             mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
#         if results.right_hand_landmarks:
#             mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
#         if results.face_landmarks:
#             mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION)

#         cv2.imshow('Real-Time Action Identifier', image)

#         if cv2.waitKey(10) & 0xFF == ord('q'):
#             break

# cap.release()
# cv2.destroyAllWindows()













import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Try loading possible model files (original repo used 'Weigths.keras')
MODEL_NAMES = ['Weigths.keras', 'Weigths_new.keras', 'action.h5', 'Weigths.h5']
model = None
for name in MODEL_NAMES:
    if os.path.exists(name):
        try:
            model = load_model(name)
            print(f"[INFO] Loaded model: {name}")
            break
        except Exception as e:
            print(f"[WARN] Found {name} but failed to load: {e}")
if model is None:
    print("[ERROR] No model loaded. Put your trained model file (Weigths.keras or action.h5) in the project folder.")
    exit(1)

# Actions (must match training order)
actions = np.array(['good_work', 'peace', 'heart'])

# Sequence length used during training
sequence_length = 30
sequence = []

# MediaPipe models & nicer drawing specs to make nodes/lines visible
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
pose_spec = mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=4)
conn_spec = mp_drawing.DrawingSpec(color=(0,200,0), thickness=2)
hand_spec = mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=4)
hand_conn = mp_drawing.DrawingSpec(color=(0,0,200), thickness=2)
face_spec = mp_drawing.DrawingSpec(color=(200,200,200), thickness=1, circle_radius=1)

def extract_keypoints(results):
    # Pose (33 * 4)
    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33 * 4)

    # Face (468 * 3)
    if results.face_landmarks:
        face = np.array([[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468 * 3)

    # Left hand (21 * 3)
    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21 * 3)

    # Right hand (21 * 3)
    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21 * 3)

    return np.concatenate([pose, face, lh, rh])

# Try to open camera index 0 first, fallback to others if needed (Windows uses CAP_DSHOW)
def open_camera(max_index=3):
    for i in range(max_index+1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"[INFO] Camera opened at index {i}")
                return cap
            cap.release()
    return None

cap = open_camera(3)
if cap is None:
    print("[ERROR] Could not open camera. Ensure it's not used by another app and allowed in Windows privacy settings.")
    exit(1)

with mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    print("Starting webcam. Press 'q' in the window to quit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (camera disconnected?). Exiting ...")
            break

        # Mirror the frame if you prefer (uncomment if original did that)
        # frame = cv2.flip(frame, 1)

        # Prepare image and run detection
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract keypoints and use for prediction
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        if len(sequence) > sequence_length:
            sequence.pop(0)

        if len(sequence) == sequence_length:
            input_data = np.expand_dims(sequence, axis=0).astype(np.float32)
            try:
                res = model.predict(input_data, verbose=0)[0]
                predicted_class = actions[np.argmax(res)]
                confidence = np.max(res)
                if confidence > 0.6:
                    cv2.putText(image, f'{predicted_class} ({confidence:.2f})',
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            except Exception as e:
                # if prediction fails show error once and continue
                print("[ERROR] model.predict failed:", e)
                # optional: break or continue
                # break

        # Draw landmarks (use nicer specs)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                      landmark_drawing_spec=pose_spec, connection_drawing_spec=conn_spec)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                      landmark_drawing_spec=hand_spec, connection_drawing_spec=hand_conn)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                      landmark_drawing_spec=hand_spec, connection_drawing_spec=hand_conn)
        if results.face_landmarks:
            mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                      landmark_drawing_spec=face_spec, connection_drawing_spec=face_spec)

        cv2.imshow('Real-Time Action Identifier', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
