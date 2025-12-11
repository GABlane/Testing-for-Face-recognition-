from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import json
import numpy as np
import face_recognition

from database import Face, SessionLocal

app = FastAPI()

# 1. Allow the browser to talk to the server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper: Turn an image into a list of numbers (embedding)
def get_face_embedding(image_path):
    # Load image file
    image = face_recognition.load_image_file(image_path)
    # Get the face encoding (returns a list of faces found)
    encodings = face_recognition.face_encodings(image)
    
    # If a face was found, return the first one
    if len(encodings) > 0:
        return encodings[0].tolist() 
    return None

@app.post("/register-face")
async def register_face(name: str = Form(...), image: UploadFile = File(...)):
    db = SessionLocal()
    
    # Save uploaded image locally
    os.makedirs("uploads", exist_ok=True)
    path = f"uploads/{image.filename}"
    with open(path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # Convert image to numbers
    embedding = get_face_embedding(path)
    
    if embedding is None:
        return {"status": "error", "message": "No face detected! Try again."}

    # Save to Database
    new_face = Face(name=name, embedding=json.dumps(embedding))
    db.add(new_face)
    db.commit()
    db.refresh(new_face)

    return {"status": "registered", "id": new_face.id, "name": name}

@app.post("/verify-face")
async def verify_face(image: UploadFile = File(...)):
    db = SessionLocal()
    
    # Save temp image
    os.makedirs("uploads", exist_ok=True)
    path = f"uploads/temp_verify.jpg" 
    with open(path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # Get numbers for the uploaded face
    uploaded_embedding = get_face_embedding(path)
    
    if uploaded_embedding is None:
        return {"success": False, "message": "No face detected in camera"}

    # Get all registered faces
    faces = db.query(Face).all()
    
    # Settings
    threshold = 0.5  # Lower number = stricter matching
    matched_name = "Unknown"
    is_match = False

    # Compare against every face in the DB
    for face in faces:
        stored_embedding = json.loads(face.embedding)
        
        # MATH: Calculate Euclidean distance
        # 0.0 means exact same image. 0.4 is very close. 0.9 is different person.
        dist = np.linalg.norm(np.array(stored_embedding) - np.array(uploaded_embedding))
        
        print(f"Checking {face.name}: Distance is {dist}") # Check your terminal to see this!

        if dist < threshold:
            is_match = True
            matched_name = face.name
            break # We found the person!

    return {"success": is_match, "matched_with": matched_name}