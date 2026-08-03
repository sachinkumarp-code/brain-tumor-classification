import torch
import torch.nn as nn
from PIL import Image

# Importing your custom MLOps modules
from dataset import BrainMRIDataset, brain_mri_scanner
from model import BrainTumorModel

model = BrainTumorModel()
model.load_state_dict(torch.load("../models/brain_tumor_model.pth"))
model.eval()
image_path = "../data/Testing/pituitary/Te-pi_1.jpg"
image = Image.open(image_path).convert("RGB")
input_tensor = brain_mri_scanner(image)
input_tensor = input_tensor.unsqueeze(0)
output = model(input_tensor)
predicted_idx = torch.argmax(output, dim=1).item()
class_names = ["glioma", "meningioma", "notumor", "pituitary"]
print(class_names[predicted_idx])
