from __future__ import division, print_function
import os
import cv2
import numpy as np
import dlib
from flask import Flask, render_template, request, redirect, url_for, Response
from werkzeug.utils import secure_filename
from imutils import face_utils
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# ==== TSDR MODEL SETUP ====
MODEL_PATH = 'C:\Projects\DAMMM3\models\model.h5'
model = load_model(MODEL_PATH)

def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def equalize(img):
    return cv2.equalizeHist(img)

def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    return img / 255.0

def getClassName(classNo):
    classes = [  # index 0 to 42
        'Speed Limit 20 km/h', 'Speed Limit 30 km/h', 'Speed Limit 50 km/h', 'Speed Limit 60 km/h',
        'Speed Limit 70 km/h', 'Speed Limit 80 km/h', 'End of Speed Limit 80 km/h',
        'Speed Limit 100 km/h', 'Speed Limit 120 km/h', 'No passing',
        'No passing for vechiles over 3.5 metric tons', 'Right-of-way at the next intersection',
        'Priority road', 'Yield', 'Stop', 'No vechiles', 'Vechiles over 3.5 metric tons prohibited',
        'No entry', 'General caution', 'Dangerous curve to the left', 'Dangerous curve to the right',
        'Double curve', 'Bumpy road', 'Slippery road', 'Road narrows on the right', 'Road work',
        'Traffic signals', 'Pedestrians', 'Children crossing', 'Bicycles crossing',
        'Beware of ice/snow', 'Wild animals crossing', 'End of all speed and passing limits',
        'Turn right ahead', 'Turn left ahead', 'Ahead only', 'Go straight or right',
        'Go straight or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
        'End of no passing', 'End of no passing by vechiles over 3.5 metric tons'
    ]
    return classes[classNo]

def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img = np.asarray(img)
    img = cv2.resize(img, (32, 32))
    img = preprocessing(img)
    img = img.reshape(1, 32, 32, 1)
    predictions = model.predict(img)
    classIndex = np.argmax(predictions, axis=1)[0]
    return getClassName(classIndex)

# ==== DROWSINESS DETECTION SETUP ====
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("C:\Projects\DAMMM3\models\shape_predictor_68_face_landmarks.dat")
sleep, drowsy, active = 0, 0, 0
status, color = "", (0, 0, 0)

def compute(ptA, ptB):
    return np.linalg.norm(ptA - ptB)

def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)
    if ratio > 0.25:
        return 2
    elif 0.21 < ratio <= 0.25:
        return 1
    else:
        return 0

def generate_frames():
    global sleep, drowsy, active, status, color
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)

            left_blink = blinked(landmarks[36], landmarks[37], landmarks[38],
                                 landmarks[41], landmarks[40], landmarks[39])
            right_blink = blinked(landmarks[42], landmarks[43], landmarks[44],
                                  landmarks[47], landmarks[46], landmarks[45])

            if left_blink == 0 or right_blink == 0:
                sleep += 1
                drowsy = active = 0
                if sleep > 6:
                    status = "SLEEPING !!!"
                    color = (255, 0, 0)
            elif left_blink == 1 or right_blink == 1:
                drowsy += 1
                sleep = active = 0
                if drowsy > 6:
                    status = "Drowsy !"
                    color = (0, 0, 255)
            else:
                active += 1
                sleep = drowsy = 0
                if active > 6:
                    status = "Active :)"
                    color = (0, 255, 0)

            cv2.putText(frame, status, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, color, 3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()

# ==== ROUTES ====
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    f = request.files['file']
    file_path = os.path.join('uploads', secure_filename(f.filename))
    f.save(file_path)
    result = model_predict(file_path, model)
    return render_template('result.html', prediction=result)

@app.route('/drowsiness')
def drowsiness():
    return render_template('drowsiness.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
