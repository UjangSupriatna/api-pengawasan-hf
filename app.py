import os
import cv2
import numpy as np
import csv
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI()

# CORS biar bisa diakses dari CodeIgniter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load cascade classifiers
CASCADE_DIR = os.path.join(os.path.dirname(__file__), 'cascade')
face_cascade = cv2.CascadeClassifier(os.path.join(CASCADE_DIR, 'haarcascade_frontalface_default.xml'))
profile_face_cascade = cv2.CascadeClassifier(os.path.join(CASCADE_DIR, 'haarcascade_profileface.xml'))
eye_cascade = cv2.CascadeClassifier(os.path.join(CASCADE_DIR, 'haarcascade_eye.xml'))

# Folder data
DATA_DIR = '/data'
os.makedirs(DATA_DIR, exist_ok=True)


def save_to_csv(user_id: str, prediction: str):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = os.path.join(DATA_DIR, f"{user_id}_pengawasan.csv")
    with open(filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, user_id, 'User', prediction])


def predict_image(img_array, user_id: str) -> str:
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # Deteksi wajah depan
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Kalau tidak ketemu, coba wajah profile
    if len(faces) == 0:
        faces = profile_face_cascade.detectMultiScale(gray, 1.3, 5)

    # Tidak ada wajah
    if len(faces) == 0:
        save_to_csv(user_id, 'Mencurigakan')
        return 'Mencurigakan'

    # Lebih dari 1 wajah
    if len(faces) > 1:
        save_to_csv(user_id, 'Mencurigakan')
        return 'Mencurigakan'

    # Cek mata di wajah yang terdeteksi
    for (x, y, w, h) in faces:
        gray_face = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(gray_face)

        if len(eyes) == 0:
            save_to_csv(user_id, 'Mencurigakan')
            return 'Mencurigakan'

        save_to_csv(user_id, 'Normal')
        return 'Normal'

    save_to_csv(user_id, 'Mencurigakan')
    return 'Mencurigakan'


@app.get("/")
def greet_json():
    return {"status": "ok", "service": "api-pengawasan", "endpoints": ["/predict", "/health"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), user_id: str = Form(...)):
    if not file:
        return JSONResponse(status_code=400, content={"error": "No file part"})

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    img_array = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img_array is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image format"})

    if not user_id:
        return JSONResponse(status_code=400, content={"error": "User ID is required"})

    prediction = predict_image(img_array, user_id)

    return {"prediction": prediction}
