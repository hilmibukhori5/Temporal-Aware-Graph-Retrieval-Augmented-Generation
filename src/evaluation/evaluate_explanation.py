import pandas as pd

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "outputs/evaluation/"
    "explanation_scores.csv"
)

# ============================================
# LOAD DATA
# ============================================

print("\nLoading explanation evaluation...")

df = pd.read_csv(INPUT_PATH)

print(f"Rows: {len(df)}")

# ============================================
# EXPECTED FORMAT
# ============================================

# stock
# explanation
# relevance
# coherence
# financial_logic

# ============================================
# AVERAGE SCORES
# ============================================

avg_relevance = df[
    'relevance'
].mean()

avg_coherence = df[
    'coherence'
].mean()

avg_financial_logic = df[
    'financial_logic'
].mean()

# ============================================
# OVERALL SCORE
# ============================================

overall_score = (

    avg_relevance

    +

    avg_coherence

    +

    avg_financial_logic

) / 3

# ============================================
# OUTPUT
# ============================================

print("\n================================")
print("EXPLAINABILITY EVALUATION")
print("================================")

print(f"Relevance Score      : {avg_relevance:.4f}")

print(f"Coherence Score      : {avg_coherence:.4f}")

print(f"Financial Logic Score: {avg_financial_logic:.4f}")

print(f"Overall Score        : {overall_score:.4f}")