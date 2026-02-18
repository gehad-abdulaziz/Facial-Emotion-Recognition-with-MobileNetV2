# Facial Emotion Recognition with MobileNetV2

A deep learning pipeline that classifies facial expressions into 5 emotion categories using transfer learning on the FER2013 dataset.

---

## Overview

This project fine-tunes **MobileNetV2** (pre-trained on ImageNet) to recognize facial emotions from 48×48 grayscale images. The original 7-class FER2013 problem is simplified into 5 classes to reduce label imbalance and improve generalization.

| Original Labels | Mapped To |
|---|---|
| angry | angry |
| happy | happy |
| sad | sad |
| neutral | neutral |
| fear, disgust, surprise | confused |

---

## Dataset

[FER2013](https://www.kaggle.com/datasets/msambare/fer2013) — a Kaggle dataset of ~35,000 grayscale face images across 7 emotion categories, split into `train` and `test` folders.

---

## Project Structure

```
emotional-face/
├── emotional-face_.ipynb    # Main notebook (all steps end-to-end)
├── best_model.h5            # Best checkpoint saved during training
└── emotion_model_final.h5   # Final saved model
```

---

## Pipeline

The notebook walks through the full pipeline in 12 steps:

1. **Explore the Dataset** — count images per class and display distribution percentages
2. **Visualize Samples** — plot one image per emotion to confirm dataset structure
3. **Merge & Remap Classes** — consolidate `fear`, `disgust`, `surprise` → `confused`
4. **Data Generators** — apply augmentation (rotation, flip, zoom) on training data; rescale only for test
5. **Build the Model** — MobileNetV2 frozen base + custom head (GAP → Dense 128 → Softmax 5)
6. **Define Callbacks** — EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
7. **Phase 1 Training** — train only the custom head (base frozen), up to 20 epochs
8. **Phase 2 Fine-Tuning** — unfreeze last 30 layers of MobileNetV2, train with `lr=1e-5`, up to 10 epochs
9. **Save the Model** — export final model as `.h5`
10. **Plot Training Curves** — accuracy and loss plots for both phases
11. **Evaluate on Test Set** — classification report + confusion matrix
12. **Download Best Model** — direct download link from Kaggle environment

---

## Model Architecture

```
MobileNetV2 (ImageNet weights, frozen in Phase 1)
    └── GlobalAveragePooling2D
        └── Dense(128, relu)
            └── Dense(5, softmax)
```

**Optimizer:** Adam (`lr=1e-3` Phase 1 / `lr=1e-5` Phase 2)  
**Loss:** Categorical Crossentropy  
**Input shape:** (224, 224, 3) — grayscale images replicated to 3 channels

---

## How to Run

This notebook is designed to run on **Kaggle**. To use it:

1. Go to [Kaggle](https://www.kaggle.com) and create a new notebook
2. Add the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) as input
3. Upload and run `emotional-face_.ipynb`

To run locally, update the `train_dir` and `test_dir` paths in Step 1 to point to your local FER2013 directory.

```python
train_dir = '/path/to/fer2013/train'
test_dir  = '/path/to/fer2013/test'
```

Install dependencies:

```bash
pip install tensorflow scikit-learn matplotlib seaborn
```

---

## Requirements

- Python 3.8+
- TensorFlow / Keras 2.x
- scikit-learn
- matplotlib
- seaborn

---

## Results

After two-phase training, the model is evaluated on the held-out test set with a full classification report and confusion matrix. The best checkpoint is saved automatically via `ModelCheckpoint`.

---

## License

This project is open-source and available under the [MIT License](LICENSE).
