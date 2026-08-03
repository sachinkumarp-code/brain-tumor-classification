import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Importing your custom MLOps modules
from dataset import BrainMRIDataset, brain_mri_scanner
from model import BrainTumorModel

train_dataset = BrainMRIDataset("../data/Training",transform=brain_mri_scanner)
train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True)
model = BrainTumorModel()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()

loss_history = []
epochs = 5
for epoch in range(epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    loss_history.append(loss.item())

print(f"Epoch {epoch+1}/{epochs} | Final Batch Loss: {loss.item()}")
print(loss_history)

plt.plot(loss_history, marker = "o", color = 'blue')
plt.title("Training loss over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()
torch.save(model.state_dict(), "../models/brain_tumor_model.pth")

