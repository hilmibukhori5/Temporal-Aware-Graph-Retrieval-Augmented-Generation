import pandas as pd

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    classification_report,

    confusion_matrix,

    balanced_accuracy_score
)

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "outputs/evaluation/"
    "prediction_results.csv"
)

# ============================================
# LOAD RESULTS
# ============================================

print("\nLoading prediction results...")

df = pd.read_csv(INPUT_PATH)

print(f"Rows: {len(df)}")

# ============================================
# LABELS
# ============================================

y_true = df['actual']

y_pred = df['predicted']

# ============================================
# METRICS
# ============================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

# ============================================
# OUTPUT
# ============================================

print("\n================================")
print("GRAPH RAG EVALUATION")
print("================================")

print(f"Accuracy          : {accuracy:.4f}")

print(f"Balanced Accuracy : {balanced_acc:.4f}")

print(f"Precision         : {precision:.4f}")

print(f"Recall            : {recall:.4f}")

print(f"F1 Score          : {f1:.4f}")

# ============================================
# CLASS DISTRIBUTION
# ============================================

print("\n================================")
print("CLASS DISTRIBUTION")
print("================================")

print(df['actual'].value_counts())

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n================================")
print("CONFUSION MATRIX")
print("================================")

print(cm)

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("\n================================")
print("CLASSIFICATION REPORT")
print("================================")

print(

    classification_report(
        y_true,
        y_pred,
        zero_division=0
    )
)