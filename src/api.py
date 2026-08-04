import torch
import io
from fastapi import FastAPI, File, UploadFile
from PIL import Image

# Importing your custom MLOps modules
from dataset import BrainMRIDataset, brain_mri_scanner
from model import BrainTumorModel

app = FastAPI()
model = BrainTumorModel()
model.load_state_dict(torch.load("models/brain_tumor_model.pth"))
model.eval()

@app.get("/")
def health_check():
    return {"message": "Brain Tumor API is running"}

class_names = ["glioma", "meningioma", "notumor", "pituitary"]
@app.post("/predict")

async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    input_tensor = brain_mri_scanner(image)
    input_tensor = input_tensor.unsqueeze(0)
    output = model(input_tensor)
    predicted_idx = torch.argmax(output, dim=1).item()
    class_names = ["glioma", "meningioma", "notumor", "pituitary"]
    return {"Prediction": class_names[predicted_idx]}
