from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
import os
from io import BytesIO
from PIL import Image

app = FastAPI(
    title="DermAssist AI Backend",
    description="AI-powered skin cancer screening API",
    version="1.0.0"
)

# ─── CORS Configuration ───────────────────────────────────────────────────────
# Allows the React frontend (localhost:5173) to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load TFLite Model ────────────────────────────────────────────────────────
MODEL_PATH = "skin_cancer_model.tflite"
interpreter = None
input_details = None
output_details = None

if not os.path.exists(MODEL_PATH):
    print(f"⚠️  WARNING: Model file '{MODEL_PATH}' not found.")
    print("   Please copy your skin_cancer_model.tflite into the backend/ folder.")
    print("   The /predict endpoint will return an error until the model is loaded.")
else:
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")


# ─── Image Preprocessing ──────────────────────────────────────────────────────
def preprocess_for_tflite(image_data: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid JPEG or PNG.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img_array = img.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "DermAssist AI Backend is running.",
        "model_loaded": interpreter is not None,
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": interpreter is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please add skin_cancer_model.tflite to the backend folder and restart the server."
        )

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Only JPEG and PNG are accepted."
        )

    contents = await file.read()

    try:
        input_data = preprocess_for_tflite(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    idx = int(np.argmax(output_data))
    prediction = classes[idx]
    confidence = float(output_data[0][idx])

    risk_map = {
        'mel': 'High Risk', 'bcc': 'High Risk', 'akiec': 'High Risk',
        'bkl': 'Moderate Risk', 'df': 'Moderate Risk', 'vasc': 'Moderate Risk',
        'nv': 'Low Risk',
    }

    name_map = {
        'mel': 'Melanoma', 'bcc': 'Basal Cell Carcinoma',
        'akiec': 'Actinic Keratosis', 'bkl': 'Benign Keratosis',
        'df': 'Dermatofibroma', 'vasc': 'Vascular Lesion',
        'nv': 'Melanocytic Nevi',
    }

    return {
        "diagnosis": prediction,
        "diagnosis_name": name_map[prediction],
        "risk_level": risk_map[prediction],
        "confidence": round(confidence, 4),  # 0.0 – 1.0 (frontend multiplies by 100)
        "all_scores": {classes[i]: round(float(output_data[0][i]), 4) for i in range(len(classes))}
    }


'''ye jo niche code likha hai ye koi kam nhi kar raha hai filhal , ye sirf humne hackathon mei judges ko dikhane k liye rakha tha . ye code ko likhne k piche ka logic ye tha ki : humne jo model train kiya hai usme humne dermascopic image li hai kyuki pure dataset mei vohi hai , but jo user hai voh toh dermascopic image use nhi karega voh toh always normal camera se li hui photo upload karega , ab uss photo ko dermascopic image jaisa banana padega vrna output correct nhi ayega , accuracte nhi rfahega output .

toh iss chiz ko avoid karne k liye humne kya kiya hai ki :

hum 2 parameters ka use kar skte hai 
1. metadeta checker 
iska mtlb ye hota hai ki , har image k pass kuch hidden data hota hai jise ki : focal length , wavelength , magnification ratio etc , ye sab hidden dat ko EXIF metadata bolte hai  toh hum kya karte hai ki hum apne image ki magnification ratio , focal length vgera check kar skte hai aur agar vho uss range mei rahi jo ki streched/zoomed images ki hoti hai toh fir hum samjh jayege ki image already zoomed hai aur lagbhag dermascopic se militi julti ya uske jaisi hai nhi toh agar vaisa na ho toh fir hum uspr(image pr) ye sab operations perform karege.

2.circular mask / aspect ratio 
isme kya hota  hai ki , jo dermascopic ya medical devices se li gyi images hoti hai , usme ek circular pattern hota hai , agar hume voh pattern nhi dikha toh hum samjh jayege ki image zoomed type nhi hai isliye fir hum voh operation uspe perform karege .'''


import cv2
import numpy as np
from PIL import Image, ExifTags
import os

# -------------------------------
# 1️⃣ Dull-Razor Hair Removal
# -------------------------------
def dull_razor(img):
    """
    Removes hair from skin lesion images using the Dull-Razor technique.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Blackhat filter to highlight hair
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    # Create a binary mask for hair
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    # Inpaint the hairs
    dst = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    return dst

# -------------------------------
# 2️⃣ Metadata Checker
# -------------------------------
def check_metadata(img_path):
    """
    Reads EXIF metadata and returns True if the image is likely a zoomed dermoscopic image.
    """
    try:
        img = Image.open(img_path)
        exif_data = img._getexif()
        if exif_data:
            exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items()}
            # Simple heuristic: check FocalLength or Magnification
            if 'FocalLength' in exif:
                focal_len = exif['FocalLength']
                if focal_len in [50, 60, 100]:  # Example thresholds
                    return True
    except Exception as e:
        pass
    return False

# -------------------------------
# 3️⃣ Circular Mask / Aspect Ratio Check
# -------------------------------
def is_dermoscopic(img):
    """
    Detects if an image is likely dermoscopic by checking for circular vignetting or lens rim.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
        param1=50, param2=30, minRadius=100, maxRadius=250
    )
    if circles is not None:
        return True
    # Also check aspect ratio
    h, w = img.shape[:2]
    aspect_ratio = w / h
    if 0.9 < aspect_ratio < 1.1:
        return True
    return False

# -------------------------------
# 4️⃣ Final Preprocessing Pipeline
# -------------------------------
def final_preprocess_pipeline(img_path, target_size=(224, 224), shave_hair=True):
    """
    Full preprocessing pipeline for skin lesion images:
    1. Metadata check
    2. Circular/dermoscopic check
    3. Dull-razor hair removal
    4. Resize & normalization
    """
    # Load image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Check if dermoscopic based on metadata or circular mask
    dermoscopic = check_metadata(img_path) or is_dermoscopic(img)
    
    # Only apply hair removal if not already zoomed dermoscopic
    if shave_hair and not dermoscopic:
        img = dull_razor(img)
    
    # Resize
    img = cv2.resize(img, target_size)
    # Normalize
    img = img.astype('float32') / 255.0
    return img

# -------------------------------
# 5️⃣ Fast Preprocess for Mobile / Lite Mode
# -------------------------------
def final_preprocess_fast(img_path, target_size=(128, 128)):
    """
    Fast preprocessing without hair removal (for real-time or mobile inference).
    """
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    return img.astype('float32') / 255.0