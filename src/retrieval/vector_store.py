import os
import faiss
import pickle
import numpy as np
import pandas as pd

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "data/processed/news_embeddings/"
    "news_embeddings.csv"
)

OUTPUT_DIR = (
    "data/processed/retrieval"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

FAISS_INDEX_PATH = os.path.join(

    OUTPUT_DIR,

    "news_faiss.index"
)

METADATA_PATH = os.path.join(

    OUTPUT_DIR,

    "news_metadata.pkl"
)

# ============================================
# LOAD DATA
# ============================================

print("\n================================")
print("LOADING EMBEDDING DATA")
print("================================")

df = pd.read_csv(
    INPUT_PATH
)

print(f"Rows: {len(df)}")

# ============================================
# GET EMBEDDING COLUMNS
# ============================================

embedding_cols = [

    col

    for col in df.columns

    if col.startswith(
        "embedding_"
    )
]

print("\n================================")
print("EMBEDDING INFO")
print("================================")

print(f"Embedding dimensions: {len(embedding_cols)}")

# ============================================
# CREATE EMBEDDING MATRIX
# ============================================

embeddings = df[
    embedding_cols
].values.astype(
    "float32"
)

# ============================================
# FIX C-CONTIGUOUS
# ============================================

embeddings = np.ascontiguousarray(
    embeddings
)

# ============================================
# NORMALIZE
# ============================================

faiss.normalize_L2(
    embeddings
)

# ============================================
# CREATE FAISS INDEX
# ============================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(
    dimension
)

index.add(
    embeddings
)

# ============================================
# INDEX SUMMARY
# ============================================

print("\n================================")
print("FAISS INDEX SUMMARY")
print("================================")

print(f"Total vectors : {index.ntotal}")

print(f"Dimensions    : {dimension}")

# ============================================
# SAVE INDEX
# ============================================

faiss.write_index(

    index,

    FAISS_INDEX_PATH
)

print("\n================================")
print("FAISS INDEX SAVED")
print("================================")

print(FAISS_INDEX_PATH)

# ============================================
# METADATA
# ============================================

metadata_cols = [

    'date',

    'headline',

    'cleaned_headline',

    'stock',

    'news_type',

    'topic',

    'entities',

    'event_sentiment',

    'event_type',

    'sentiment_score'
]

metadata = df[
    metadata_cols
].copy()

# ============================================
# DATE PARSING
# ============================================

metadata['date'] = pd.to_datetime(

    metadata['date'],

    errors='coerce'
)

# ============================================
# SAVE METADATA
# ============================================

with open(
    METADATA_PATH,
    "wb"
) as f:

    pickle.dump(
        metadata,
        f
    )

print("\n================================")
print("METADATA SAVED")
print("================================")

print(METADATA_PATH)

# ============================================
# NEWS TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("NEWS TYPE DISTRIBUTION")
print("================================")

print(

    metadata['news_type']
    .value_counts()
)

# ============================================
# EVENT TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("EVENT TYPE DISTRIBUTION")
print("================================")

print(

    metadata['event_type']
    .value_counts()
    .head(20)
)

# ============================================
# STOCK DISTRIBUTION
# ============================================

print("\n================================")
print("TOP STOCK DISTRIBUTION")
print("================================")

print(

    metadata['stock']
    .value_counts()
    .head(20)
)

# ============================================
# SAMPLE METADATA
# ============================================

print("\n================================")
print("SAMPLE METADATA")
print("================================")

print(

    metadata[[
        'headline',
        'news_type',
        'event_type',
        'entities'
    ]].head()
)