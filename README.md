# ✈️ Transport Mode Classification (EGT214) — CNN vs Transfer Learning

A deep learning project to classify transport images — **airplane**, **automobile**, and **truck** — using:
- **CNN_model_230648A**: a custom CNN trained from scratch
- **TL_model_230648A**: a transfer learning model using **InceptionV3** (fine-tuned)

Built with **TensorFlow / Keras** for the **EGT214 Deep Learning Project**.

---

## 💡 Objective

Develop **two** deep learning models for the same classification task and compare them in terms of:
- architecture and design decisions
- tuning / optimization techniques
- evaluation metrics (accuracy, confusion matrix, classification report)
- trade-offs (performance vs compute cost)

> ✅ Note: Per project requirements, model names include my admin number as a suffix.

---

## 📦 Dataset

- Source: `dataset_transport` (Brightspace)
- Classes: `airplane`, `automobile`, `truck`
- Train: **6000 images**
- Test/Validation: **1500 images**
- Resolution: **32×32×3** (low-res)

### Folder Structure

```text
dataset_transport/
├─ train/
│  ├─ airplane/
│  ├─ automobile/
│  └─ truck/
└─ test/
   ├─ airplane/
   ├─ automobile/
   └─ truck/
```

### ⚠️ Dataset Limitations
- **32×32** images limit detail → harder feature extraction.
- Smaller dataset increases overfitting risk → regularization and augmentation matter.

> Optional: add a preview image here  
> `![Training Data](assets/data.png)`

---

## 🧠 Model 1 — CNN_model_230648A (Custom CNN)

A CIFAR-style CNN with progressive convolution blocks and regularization.

### 🔧 Key Techniques
- **Batch Normalization** for stable learning
- **Dropout** (increasing deeper in the network) to reduce overfitting
- **Data augmentation** (rotation/shift/flip) to improve generalization
- **EarlyStopping** on validation loss

### ✅ CNN Results (Validation/Test = 1500 images)

**Accuracy:** **0.93** (93%)

**Classification Report**
```text
              precision    recall  f1-score   support

    airplane       0.95      0.94      0.94       500
  automobile       0.91      0.96      0.93       500
       truck       0.92      0.89      0.91       500

    accuracy                           0.93      1500
   macro avg       0.93      0.93      0.93      1500
weighted avg       0.93      0.93      0.93      1500
```

> Optional: add plots  
> `![CNN Curves](assets/cnn_accuracy_loss.png)`

---

## 🔁 Model 2 — TL_model_230648A (Transfer Learning)

### 🧪 Baseline Comparison (No Fine-tuning)
Multiple pre-trained models were evaluated first (feature extraction only) to compare baseline performance:

| Pre-trained model | val_loss | val_accuracy |
|---|---:|---:|
| **InceptionV3** | **0.1882** | **0.9347** |
| DenseNet121 | 0.1937 | 0.9300 |
| MobileNetV2 | 0.2003 | 0.9227 |
| VGG16 | 0.3408 | 0.8847 |
| ResNet50 | 1.0979 | 0.3960 |

✅ **InceptionV3** performed best, so it was selected for fine-tuning.

### 🧰 Final Approach (InceptionV3 Fine-tuning)
Because InceptionV3 expects larger images, the pipeline resizes **32×32 → 299×299** inside the model.

**Fine-tuning strategy**
1. **Warm-up** training with frozen backbone
2. **Unfreeze last ~50 layers** and train with a smaller learning rate
3. Use **stronger augmentation** (zoom + brightness jitter) to improve generalization

### ✅ TL Results (Fine-tuned InceptionV3)

**Loss:** **0.0589**  
**Accuracy:** **0.9820** (98.20%)

**Confusion Matrix**
```text
[[494   3   3]
 [  2 488  10]
 [  3  10 487]]
```

**Classification Report**
```text
              precision    recall  f1-score   support

    airplane       0.99      0.99      0.99       500
  automobile       0.97      0.98      0.98       500
       truck       0.97      0.97      0.97       500

    accuracy                           0.98      1500
   macro avg       0.98      0.98      0.98      1500
weighted avg       0.98      0.98      0.98      1500
```

> Optional: add plots  
> `![TL Curves](assets/tl_accuracy_loss.png)`

---

## 📊 CNN vs Transfer Learning — Comparison

| Category | CNN_model_230648A | TL_model_230648A (InceptionV3 fine-tuned) |
|---|---|---|
| Input | 32×32 | 32×32 → resized to 299×299 |
| Accuracy (test/val) | ~93% | **~98.2%** |
| Compute cost | Lower | Higher |
| Strength | Lightweight + fast | Best performance + generalization |
| Trade-off | Lower ceiling on low-res | Heavier model, more training time |

**Summary:**  
Transfer learning wins on accuracy and generalization by leveraging ImageNet features and fine-tuning, at the cost of higher compute. The custom CNN is simpler and faster, but constrained by the low-resolution dataset.

---

## 🧰 Tech Stack
- Python
- TensorFlow / Keras
- NumPy, Pandas
- scikit-learn (confusion matrix, classification report)
- Matplotlib (plots)

---

## ▶️ How to Run

1) Download `dataset_transport` from Brightspace.  
2) Open `230648A_Project.ipynb` (Colab or Jupyter).  
3) Update the dataset path in the notebook (example):
```python
directory_path = r"/path/to/dataset_transport"
train_dir = os.path.join(directory_path, "train")
val_dir   = os.path.join(directory_path, "test")
```
4) Run all cells top-to-bottom.

---

## 📁 Repo Contents

```text
.
├─ 230648A_Project.ipynb
└─ README.md
```

> If you add images for the README, place them in:
```text
assets/
├─ data.png
├─ cnn_accuracy_loss.png
└─ tl_accuracy_loss.png
```

---

## 👤 Author
**Alex (230648A)**  
EGT214 Deep Learning Project — Nanyang Polytechnic
