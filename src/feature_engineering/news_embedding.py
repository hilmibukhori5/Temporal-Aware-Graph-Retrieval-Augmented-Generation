import os
import numpy as np
import pandas as pd

from sentence_transformers import (
    SentenceTransformer
)

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "data/processed/graph/"
    "news_events.csv"
)

OUTPUT_DIR = (
    "data/processed/news_embeddings"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "news_embeddings.csv"
)

# ============================================
# LOAD MODEL
# ============================================

print("\n================================")
print("LOADING EMBEDDING MODEL")
print("================================")

model = SentenceTransformer(

    "sentence-transformers/all-MiniLM-L6-v2"
)

# ============================================
# LOAD DATA
# ============================================

print("\n================================")
print("LOADING NEWS EVENTS")
print("================================")

df = pd.read_csv(
    INPUT_PATH
)

print(f"Rows: {len(df)}")

# ============================================
# REMOVE EMPTY TEXT
# ============================================

df.dropna(

    subset=['cleaned_headline'],

    inplace=True
)

df = df[
    df['cleaned_headline']
    != ""
]

print(f"Rows after cleaning: {len(df)}")

# ============================================
# TEXTS
# ============================================

texts = df[
    'cleaned_headline'
].astype(str).tolist()

# ============================================
# GENERATE EMBEDDINGS
# ============================================

print("\n================================")
print("GENERATING EMBEDDINGS")
print("================================")

embeddings = model.encode(

    texts,

    show_progress_bar=True,

    convert_to_numpy=True
)

print("\nEmbedding shape:")

print(embeddings.shape)

# ============================================
# CREATE EMBEDDING DATAFRAME
# ============================================

embedding_df = pd.DataFrame(

    embeddings
)

embedding_df.columns = [

    f"embedding_{i}"

    for i in range(
        embedding_df.shape[1]
    )
]

# ============================================
# KEEP METADATA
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

metadata_df = df[
    metadata_cols
].reset_index(drop=True)

# ============================================
# COMBINE
# ============================================

final_df = pd.concat(

    [

        metadata_df,

        embedding_df
    ],

    axis=1
)

# ============================================
# SAVE
# ============================================

final_df.to_csv(

    OUTPUT_PATH,

    index=False
)

# ============================================
# SUMMARY
# ============================================

print("\n================================")
print("EMBEDDING FINISHED")
print("================================")

print(f"Rows: {len(final_df)}")

print(f"\nSaved to:")

print(OUTPUT_PATH)

# ============================================
# DIMENSION
# ============================================

print("\n================================")
print("EMBEDDING DIMENSION")
print("================================")

print(embeddings.shape[1])

# ============================================
# NEWS TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("NEWS TYPE DISTRIBUTION")
print("================================")

print(

    final_df['news_type']
    .value_counts()
)

# ============================================
# EVENT TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("EVENT TYPE DISTRIBUTION")
print("================================")

print(

    final_df['event_type']
    .value_counts()
    .head(20)
)

# ============================================
# SAMPLE
# ============================================

print("\n================================")
print("SAMPLE")
print("================================")

print(

    final_df[[
        'headline',
        'news_type',
        'event_type',
        'entities'
    ]].head()
)