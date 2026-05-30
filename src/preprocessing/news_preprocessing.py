import os
import re
import pandas as pd

# ============================================
# CONFIG
# ============================================

STOCK_NEWS_PATH = (
    "data/raw/news/news_headlines.csv"
)

MACRO_NEWS_PATH = (
    "data/raw/macro_news/macro_news.csv"
)

OUTPUT_DIR = (
    "data/processed/news"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "merged_news.csv"
)

# ============================================
# TEXT CLEANING FUNCTION
# ============================================

def clean_text(text):

    if pd.isna(text):

        return ""

    text = str(text)

    # ========================================
    # LOWERCASE
    # ========================================

    text = text.lower()

    # ========================================
    # REMOVE URLS
    # ========================================

    text = re.sub(
        r"http\S+",
        "",
        text
    )

    # ========================================
    # REMOVE SPECIAL CHARACTERS
    # ========================================

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    # ========================================
    # REMOVE EXTRA SPACES
    # ========================================

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()

# ============================================
# LOAD STOCK NEWS
# ============================================

print("\n================================")
print("LOADING STOCK NEWS")
print("================================")

stock_df = pd.read_csv(
    STOCK_NEWS_PATH
)

print(f"Rows: {len(stock_df)}")

# ============================================
# ADD NEWS TYPE
# ============================================

stock_df['news_type'] = "stock"

# ============================================
# ADD TOPIC COLUMN
# ============================================

stock_df['topic'] = stock_df['stock']

# ============================================
# LOAD MACRO NEWS
# ============================================

print("\n================================")
print("LOADING MACRO NEWS")
print("================================")

macro_df = pd.read_csv(
    MACRO_NEWS_PATH
)

print(f"Rows: {len(macro_df)}")

# ============================================
# RENAME MACRO COLUMNS
# ============================================

macro_df.rename(

    columns={

        "topic": "macro_topic"
    },

    inplace=True
)

# ============================================
# CREATE STOCK COLUMN
# ============================================

macro_df['stock'] = "MACRO"

# ============================================
# ADD NEWS TYPE
# ============================================

macro_df['news_type'] = "macro"

# ============================================
# CREATE TOPIC COLUMN
# ============================================

macro_df['topic'] = macro_df['macro_topic']

# ============================================
# SELECT SAME COLUMNS
# ============================================

required_cols = [

    'date',

    'headline',

    'stock',

    'source',

    'link',

    'news_type',

    'topic'
]

stock_df = stock_df[
    required_cols
]

macro_df = macro_df[
    required_cols
]

# ============================================
# MERGE DATASETS
# ============================================

print("\n================================")
print("MERGING DATASETS")
print("================================")

df = pd.concat(

    [

        stock_df,

        macro_df
    ],

    ignore_index=True
)

print(f"Combined rows: {len(df)}")

# ============================================
# REMOVE DUPLICATES
# ============================================

df.drop_duplicates(

    subset=['headline'],

    inplace=True
)

print(f"After deduplication: {len(df)}")

# ============================================
# REMOVE MISSING HEADLINES
# ============================================

df.dropna(

    subset=['headline'],

    inplace=True
)

# ============================================
# DATE PARSING
# ============================================

df['date'] = pd.to_datetime(

    df['date'],

    errors='coerce'
)

# ============================================
# REMOVE INVALID DATES
# ============================================

df.dropna(

    subset=['date'],

    inplace=True
)

# ============================================
# SORT BY DATE
# ============================================

df.sort_values(

    by='date',

    inplace=True
)

# ============================================
# CLEAN HEADLINES
# ============================================

print("\n================================")
print("CLEANING HEADLINES")
print("================================")

df['cleaned_headline'] = df[
    'headline'
].apply(clean_text)

# ============================================
# REMOVE EMPTY CLEANED TEXT
# ============================================

df = df[
    df['cleaned_headline']
    != ""
]

# ============================================
# RESET INDEX
# ============================================

df.reset_index(

    drop=True,

    inplace=True
)

# ============================================
# SAVE
# ============================================

df.to_csv(

    OUTPUT_PATH,

    index=False
)

# ============================================
# SUMMARY
# ============================================

print("\n================================")
print("PREPROCESSING FINISHED")
print("================================")

print(f"Final rows: {len(df)}")

print(f"\nSaved to:")

print(OUTPUT_PATH)

# ============================================
# DATE RANGE
# ============================================

print("\n================================")
print("DATE RANGE")
print("================================")

print(df['date'].min())

print(df['date'].max())

# ============================================
# NEWS TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("NEWS TYPE DISTRIBUTION")
print("================================")

print(

    df['news_type']
    .value_counts()
)

# ============================================
# STOCK DISTRIBUTION
# ============================================

print("\n================================")
print("STOCK DISTRIBUTION")
print("================================")

print(

    df['stock']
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

    df[[
        'date',
        'headline',
        'news_type',
        'topic'
    ]].head()
)