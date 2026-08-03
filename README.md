# Medical Imaging MLOps: Brain Tumor Classification

## Overview
This repository contains an end-to-end machine learning pipeline for classifying brain tumors (Glioma, Meningioma, Pituitary, and No Tumor) from MRI scans. The project transitions a standard Jupyter Notebook model into a modular, production-ready Python architecture.

## Project Structure
The pipeline is designed with modularity in mind, separating data processing, model architecture, and execution engines:
* `src/dataset.py`: Custom PyTorch `Dataset` and transformation logic.
* `src/model.py`: Convolutional Neural Network (CNN) architecture.
* `src/train.py`: The training engine with loss tracking and weight saving.
* `src/predict.py`: Standalone inference script for single-image diagnosis.

## Tech Stack
* **Language:** Python
* **Framework:** PyTorch, Torchvision
* **Data Processing:** PIL, NumPy
* **Visualization:** Matplotlib

## Usage
**To Train the Model:**
Run the training engine to process the dataset and save the model weights to the `models/` directory.
`python src/train.py`

**To Run Inference:**
Pass a single MRI scan through the saved model to receive a text-based diagnosis.
`python src/predict.py`