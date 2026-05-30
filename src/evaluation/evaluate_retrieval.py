import pandas as pd
import numpy as np

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "outputs/evaluation/"
    "retrieval_results.csv"
)

# ============================================
# LOAD DATA
# ============================================

print("\nLoading retrieval results...")

df = pd.read_csv(INPUT_PATH)

print(f"Rows: {len(df)}")

# ============================================
# EXAMPLE FORMAT
# ============================================

# query_id
# retrieved_relevant
# total_retrieved
# total_relevant

# ============================================
# METRICS
# ============================================

df['precision_at_k'] = (

    df['retrieved_relevant']

    /

    df['total_retrieved']
)

df['recall_at_k'] = (

    df['retrieved_relevant']

    /

    df['total_relevant']
)

# ============================================
# AVERAGE METRICS
# ============================================

avg_precision = df[
    'precision_at_k'
].mean()

avg_recall = df[
    'recall_at_k'
].mean()

# ============================================
# OUTPUT
# ============================================

print("\n================================")
print("RETRIEVAL EVALUATION")
print("================================")

print(f"Average Precision@K: {avg_precision:.4f}")

print(f"Average Recall@K   : {avg_recall:.4f}")

print("\nDetailed Results:")

print(df.head(10))