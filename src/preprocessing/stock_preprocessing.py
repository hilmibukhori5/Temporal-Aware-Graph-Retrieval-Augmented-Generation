import os
import pandas as pd
import numpy as np

# ============================================
# CONFIG
# ============================================

INPUT_DIR = "data/raw/stocks"
OUTPUT_DIR = "data/processed/stocks"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# PREPROCESS FUNCTION
# ============================================

def preprocess_stock_file(file_path):

    print(f"Processing: {file_path}")

    # ============================================
    # LOAD CSV
    # ============================================

    df = pd.read_csv(file_path)

    # ============================================
    # 1. PARSE DATETIME
    # ============================================

    df['date'] = pd.to_datetime(df['date'])

    # ============================================
    # 2. SORT ASCENDING
    # ============================================

    df = df.sort_values(by='date')

    # ============================================
    # 3. REMOVE DUPLICATES
    # ============================================

    df = df.drop_duplicates()

    # ============================================
    # 4. FILL MISSING VALUES
    # ============================================

    numeric_cols = [
        'open',
        'high',
        'low',
        'close',
        'adj close',
        'volume'
    ]

    for col in numeric_cols:

        if col in df.columns:
            df[col] = df[col].ffill()

    # Drop remaining NA
    df = df.dropna()

    # ============================================
    # SAVE OUTPUT
    # ============================================

    stock_name = os.path.basename(file_path)

    output_path = os.path.join(
        OUTPUT_DIR,
        stock_name
    )

    df.to_csv(output_path, index=False)

    print(f"Saved -> {output_path}")
    print(df.head())

    return df


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":

    stock_files = [
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".csv")
    ]

    for file in stock_files:

        file_path = os.path.join(INPUT_DIR, file)

        try:
            preprocess_stock_file(file_path)

        except Exception as e:
            print(f"Error processing {file}: {e}")