![Python](https://img.shields.io/badge/Python-3.10-blue)
![Framework](https://img.shields.io/badge/Framework-Flask-green)
![Deep Learning](https://img.shields.io/badge/Model-PyTorch-red)
![Status](https://img.shields.io/badge/Status-Active-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

# Smart Waste Classification System
ResNet18 Transfer Learning · PyTorch · Streamlit

## Project Structure
```
waste_classifier/
├── model.py          # ResNet18 architecture + class definitions
├── train.py          # Training loop, evaluation, confusion matrix
├── app.py            # Streamlit web app
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download TrashNet dataset
- Download from: https://github.com/garythung/trashnet
- Extract so the folder structure looks like:
```
dataset/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

### 3. Train the model
```bash
python train.py
```
This saves:
- `waste_model.pth` — best model checkpoint
- `confusion_matrix.png` — evaluation confusion matrix
- `training_curves.png` — loss and accuracy curves

Training runs for 15 epochs. On CPU it takes ~30-60 min.
On a GPU (Colab/Kaggle) it takes ~5-10 min.

### 4. Run the Streamlit app
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

## Model Details
- **Base:** ResNet18 pretrained on ImageNet
- **Transfer learning:** All base layers frozen, only the final FC layer trained
- **Input:** 224×224 RGB images
- **Output:** 6 classes → mapped to Recyclable / Hazardous

## Augmentation Applied
- Random horizontal + vertical flip
- Random rotation (±20°)
- Color jitter (brightness, contrast, saturation)
- Normalize with ImageNet mean/std

## Evaluation Metrics
- Accuracy, Precision, Recall (weighted)
- Confusion matrix (saved as PNG)
- Full classification report printed after training

## Run on Google Colab
Upload all files to Colab, mount Drive for dataset, then:
```python
!python train.py
!pip install streamlit pyngrok
# Use pyngrok to expose Streamlit publicly
```
