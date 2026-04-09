# 🇺🇿 Uzbek Sentiment Analysis — BERT Fine-Tuning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Fine-tuning a multilingual BERT model to classify Uzbek text as Positive or Negative sentiment** 🔬

</div>

---

## ✨ What is this project?

This project fine-tunes the pre-trained **`nlptown/bert-base-multilingual-uncased-sentiment`** model on an Uzbek-language sentiment analysis dataset. The model is adapted to classify Uzbek text into **two categories**:

| Label | Meaning |
|-------|---------|
| ✅ `positive` | Positive sentiment |
| ❌ `negative` | Negative sentiment |

---

## 📸 Demo — Model Predictions

After fine-tuning, the model correctly classifies real Uzbek sentences:

```
Input  → "Hammasi bir tiynga qimmat dasturlar"
Output → ❌ negative  (score: 99.91%)

Input  → "Bu mashina judayam chiroyli"
Output → ✅ positive  (score: 99.87%)

Input  → "Mening tobim biroz yomonlashdi"
Output → ❌ negative  (score: 99.64%)

Input  → "Habib dunyodagi eng yaxshi jangchilardan biri"
Output → ✅ positive  (score: 99.86%)
```

> 🎯 **Average confidence: ~99.8%** — the model is very decisive after fine-tuning!

---

## 🏗️ Project Architecture

```
📦 Project
├── 📓 Project10-checkpoint.ipynb   ← Main notebook
├── 🤖 uz_sentiment_model/          ← Checkpoint saves per epoch
└── 💾 uz_sentiment_model_1/        ← Final saved model + tokenizer
```

---

## 📚 Tech Stack

| Component | Tool |
|----------|------|
| 🔡 **Tokenizer** | `AutoTokenizer` (bert-base-multilingual-uncased) |
| 🧠 **Base Model** | `nlptown/bert-base-multilingual-uncased-sentiment` |
| 📦 **Framework** | HuggingFace `transformers` + `Trainer` API |
| 🗂️ **Dataset** | [`DGurgurov/uzbek_sa`](https://huggingface.co/datasets/DGurgurov/uzbek_sa) |
| ⚡ **Hardware** | CUDA GPU / CPU fallback |

---

## 📊 Training Results

Training ran for **5 epochs** with batch size 8 and learning rate `2e-5`:

| Epoch | 🏋️ Training Loss | 🔍 Validation Loss |
|-------|-----------------|-------------------|
| 1     | 0.3386          | 0.3293            |
| 2     | 0.2242          | 0.4042            |
| 3     | 0.1561          | 0.4008            |
| 4     | 0.1040          | 0.4974            |
| 5     | 0.0884          | 0.5394            |

> ⚠️ **Note:** The rising validation loss from epoch 2 onward suggests **overfitting**. Consider adding early stopping or using more training data / regularization techniques for better generalization.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/jonibek21-ML/Model-for-Sentiment-Analysis.git
cd uzbek-sentiment-analysis
```

### 2. Install dependencies

```bash
pip install torch transformers datasets
```

### 3. Run the notebook

```bash
jupyter notebook Project10-checkpoint.ipynb
```

### 4. Use the trained model directly

```python
from transformers import pipeline

pipe = pipeline("sentiment-analysis", model="./uz_sentiment_model_1")

result = pipe("Bu film juda ajoyib edi!")
print(result)
# [{'label': 'positive', 'score': 0.998}]
```

---

## ⚙️ Training Configuration

```python
TrainingArguments(
    num_train_epochs        = 5,
    per_device_train_batch_size = 8,
    learning_rate           = 2e-5,
    weight_decay            = 0.01,
    eval_strategy           = "epoch",
    fp16                    = True,   # if CUDA available
    save_strategy           = "epoch"
)
```

---

## 🧠 Model Details

- **Base model:** `nlptown/bert-base-multilingual-uncased-sentiment` (~200M parameters)
- **Original head:** 5-class (star ratings 1–5)
- **Fine-tuned head:** 2-class (negative / positive)
- **Max token length:** 256

The classifier head weights were **re-initialized** due to size mismatch (5 → 2 classes), while the BERT backbone weights were retained from pre-training.

---

## 💡 Possible Improvements

- [ ] 📈 Add accuracy / F1 score metrics during evaluation
- [ ] 🛑 Use **early stopping** to prevent overfitting
- [ ] 🔄 Try **data augmentation** for the Uzbek dataset
- [ ] 🤗 Push the model to HuggingFace Hub
- [ ] 🌐 Build a simple Gradio demo app

---

## 👤 Author
Jonibek Abdurahmonov
Made with ❤️ and a lot of GPU time.  
Feel free to ⭐ the repo if you found it useful!

---
