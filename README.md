# Bone Age Prediction from Hand X-rays

Course project for Pattern Recognition and Machine Learning (Sem 5). Predicts a child's bone age from a hand radiograph using the [RSNA Bone Age dataset](https://www.kaggle.com/datasets/kmader/rsna-bone-age) (~12,600 images).

Two tasks:
- **Regression**: predict the exact bone age in months with an ensemble of three CNNs.
- **Classification**: sort images into 4 age groups, comparing classical ML on CNN features against a fine-tuned ResNet50.

## Results

**Regression** (test set, 70/15/15 split)

| Model | MAE (months) | RMSE | R² |
|---|---|---|---|
| ResNet50 | 9.62 | 13.74 | 0.888 |
| EfficientNet-B4 | 8.94 | 13.38 | 0.894 |
| SE-ResNeXt50 | 8.78 | 13.22 | 0.896 |
| **Weighted ensemble** | **8.53** | **12.74** | **0.904** |

Ensemble weights come from a linear regression over the three models' predictions. Male and female MAE are 8.54 and 8.53 months, so there is no gender bias.

**Classification** (classes: 0–2, 2–10, 10–15, >15 years)

| Model | Test accuracy |
|---|---|
| Random Forest | 56.4% |
| Logistic Regression | 59.4% |
| MLP | 58.0% |
| SVM (RBF) | 61.6% |
| **Fine-tuned ResNet50** | **84.7%** (Cohen's kappa 0.71) |

The classical models use frozen ResNet50 features (2048-d). Grad-CAM shows the fine-tuned model focuses on the carpal bones and finger joints.

**Cross-dataset test**: the ensemble trained on RSNA reaches MAE 10.81 months and R² 0.93 on the unseen Digital Hand Atlas (1,390 images). The labels there are whole years only, which accounts for most of the higher MAE. Details are in `Research/PRML_digital_hand__atlas.pdf`.

## Files

| File | What it is |
|---|---|
| `T2_PRML_Regression.ipynb` | Hand cropping, augmentation, training the 3 CNNs (L1 loss, mixed precision), ensemble, gender bias analysis |
| `T2_PRML_Classification.ipynb` | ResNet50 fine-tuning, Grad-CAM, kappa, and the classical ML baselines |
| `PRML_Report.pdf` | Project report |
| `PRML_ppt.pdf` | Presentation slides |
| `Research/PRML_digital_hand__atlas.pdf` | Cross-dataset generalization slides |

## Running it

The notebooks were run on Kaggle with a GPU. The dataset downloads automatically via `kagglehub`.

```
pip install kagglehub timm albumentations opencv-python torch torchvision scikit-learn
```

Trained weights: [Google Drive](https://drive.google.com/drive/folders/1l1P8bN_8cGPZmilIDpzuE_9PTAcBJA0O?usp=sharing)

## Team

Jovan Moris D, Jagadeesh K K, Tarun Mamillapalli

**Tech:** Python, PyTorch, timm, Albumentations, OpenCV, scikit-learn, TensorFlow/Keras (feature extraction)
