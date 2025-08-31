"""
Real‑time driver drowsiness detection using dlib face landmarks (68‑point model).
Press ESC to quit.
"""

# --- Imports --------------------------------------------------------------
import cv2                         # OpenCV for video I/O and drawing
import numpy as np                 # NumPy for math
import dlib                        # dlib for face detection & landmarks
from imutils import face_utils     # Handy dlib‑to‑NumPy conversion

# --- Camera setup ---------------------------------------------------------
cap = cv2.VideoCapture(0)                       # 0 = default webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BRIGHTNESS, 180)

# --- dlib models ----------------------------------------------------------
detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
# Make sure the .dat file is in your working directory (or give an absolute path).

# --- State counters -------------------------------------------------------
sleep  = 0
drowsy = 0
active = 0
status = ""
color  = (0, 0, 0)      # text color (B, G, R)

# --------------------------------------------------------------------------
def euclidean_dist(pt_a, pt_b):
    """Return Euclidean distance between two (x, y) points."""
    return np.linalg.norm(pt_a - pt_b)

def eye_aspect_ratio(p1, p2, p3, p4, p5, p6):
    """
    Compute eye aspect ratio (EAR) for one eye.

    Parameters are six (x, y) landmarks ordered:
    p1–p6: [left‑corner, upper‑left, upper‑right, right‑corner,
            lower‑right, lower‑left] for the given eye.
    """
    vertical_sum = euclidean_dist(p2, p4) + euclidean_dist(p3, p5)
    horizontal   = euclidean_dist(p1, p6)
    ratio        = vertical_sum / (2.0 * horizontal)

    # Return a coarse eye state code:
    # 2 = open, 1 = drowsy (half‑closed), 0 = closed
    if ratio > 0.25:
        return 2
    elif ratio > 0.21:             # 0.21 < ratio ≤ 0.25
        return 1
    else:
        return 0

# --- Main loop ------------------------------------------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # camera read failed

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        # Process each detected face
        for face in faces:
            x1, y1 = face.left(),  face.top()
            x2, y2 = face.right(), face.bottom()

            face_frame = frame.copy()
            cv2.rectangle(face_frame, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

            # Detect landmarks -> NumPy array of shape (68, 2)
            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)

            # EAR for both eyes
            left_eye_state  = eye_aspect_ratio(
                landmarks[36], landmarks[37], landmarks[38],
                landmarks[41], landmarks[40], landmarks[39]
            )
            right_eye_state = eye_aspect_ratio(
                landmarks[42], landmarks[43], landmarks[44],
                landmarks[47], landmarks[46], landmarks[45]
            )

            # --- Update state counters ----------------------------------
            if left_eye_state == 0 or right_eye_state == 0:
                sleep += 1
                drowsy = active = 0
                if sleep > 6:
                    status, color = "SLEEPING !!!", (255, 0, 0)

            elif left_eye_state == 1 or right_eye_state == 1:
                drowsy += 1
                sleep = active = 0
                if drowsy > 6:
                    status, color = "Drowsy !", (0, 0, 255)

            else:  # eyes open
                active += 1
                sleep = drowsy = 0
                if active > 6:
                    status, color = "Active :)", (0, 255, 0)

            # --- Draw overlays -----------------------------------------
            cv2.putText(frame, status, (100, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

            # Show all 68 landmarks (for debugging/visualization)
            for (x, y) in landmarks:
                cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

        # --- Display windows -------------------------------------------
        cv2.imshow("Frame", frame)
        cv2.imshow("Result of detector", face_frame)

        # ESC key (27) to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
