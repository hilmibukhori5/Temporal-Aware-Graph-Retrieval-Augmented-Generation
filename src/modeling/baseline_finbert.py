import os
import glob
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

from sklearn.model_selection import (
    train_test_split
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from scipy.special import softmax

# ============================================
# CONFIG
# ============================================

LABEL_PATH = (
    "data/processed/labels/"
    "ground_truth_labels.csv"
)

MODEL_NAME = (
    "ProsusAI/finbert"
)

# ============================================
# LOAD LABELS
# ============================================

print("\n================================")
print("LOADING LABELS")
print("================================")

df = pd.read_csv(
    LABEL_PATH
)

# ============================================
# CLEAN DATA
# ============================================

df['stock'] = (
    df['stock']
    .astype(str)
    .str.upper()
    .str.strip()
)

df['headline'] = (
    df['headline']
    .astype(str)
    .str.strip()
)

df['target'] = (
    df['actual_label']
    .astype(int)
)

df = df.dropna(
    subset=[
        'headline',
        'target'
    ]
)

print(f"Rows: {len(df)}")

print("\nSample:")
print(df.head())

# ============================================
# REMOVE EMPTY HEADLINES
# ============================================

df = df[
    df['headline'].str.len() > 5
]

print(f"\nRows after cleaning: {len(df)}")

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = (

    train_test_split(

        df['headline'],

        df['target'],

        test_size=0.2,

        random_state=42,

        stratify=df['target']
    )
)

print("\n================================")
print("TRAIN TEST SPLIT")
print("================================")

print(f"Train size: {len(X_train)}")
print(f"Test size : {len(X_test)}")

# ============================================
# LOAD FINBERT
# ============================================

print("\n================================")
print("LOADING FINBERT")
print("================================")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

model.to(device)

print(f"Using device: {device}")

# ============================================
# FINBERT PREDICTION FUNCTION
# ============================================

def finbert_predict(text):

    inputs = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        padding=True,

        max_length=128
    )

    inputs = {

        k: v.to(device)

        for k, v in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

    logits = outputs.logits.cpu().numpy()[0]

    probs = softmax(logits)

    # ========================================
    # FINBERT LABELS
    # ========================================

    # 0 = positive
    # 1 = negative
    # 2 = neutral

    positive_prob = probs[0]

    negative_prob = probs[1]

    # ========================================
    # BINARY CLASSIFICATION
    # ========================================

    if positive_prob >= negative_prob:

        return 1

    else:

        return 0

# ============================================
# PREDICTION LOOP
# ============================================

print("\n================================")
print("RUNNING FINBERT")
print("================================")

y_pred = []

for idx, text in enumerate(X_test):

    pred = finbert_predict(text)

    y_pred.append(pred)

    if idx % 100 == 0:

        print(
            f"Processed {idx}/{len(X_test)}"
        )

y_pred = np.array(y_pred)

# ============================================
# METRICS
# ============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

# ============================================
# RESULTS
# ============================================

print("\n================================")
print("FINBERT")
print("================================")

print(f"Accuracy          : {accuracy:.4f}")

print(f"Balanced Accuracy : {balanced_acc:.4f}")

print(f"Precision         : {precision:.4f}")

print(f"Recall            : {recall:.4f}")

print(f"F1 Score          : {f1:.4f}")

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ============================================
# SAVE PREDICTIONS
# ============================================

results_df = pd.DataFrame({

    'headline':
    X_test.values,

    'actual':
    y_test.values,

    'predicted':
    y_pred
})

os.makedirs(
    "outputs/baselines",
    exist_ok=True
)

results_df.to_csv(

    "outputs/baselines/"
    "finbert_predictions.csv",

    index=False
)

print("\nSaved predictions:")
print(
    "outputs/baselines/"
    "finbert_predictions.csv"
)