import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class BrainMRIDataset(Dataset):
    def __init__(self, data_dir, transform = None):
        self.data_dir = data_dir
        self.image_paths = []
        self.labels = []
        self.transform = transform

        class_to_idx = {
            "glioma" : 0,
            "meningioma" : 1,
            "notumor" : 2,
            "pituitary" : 3
        }

        for class_name, label_idx in class_to_idx.items():
            class_folder_path = os.path.join(self.data_dir, class_name)
            for image_name in os.listdir(class_folder_path):
                img_path = os.path.join(class_folder_path, image_name)
                self.image_paths.append(img_path)
                self.labels.append(label_idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


brain_mri_scanner = transforms.Compose([transforms.Resize((224, 224 )), transforms.ToTensor()])

