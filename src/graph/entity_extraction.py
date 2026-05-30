import os
import re
import pandas as pd

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "data/processed/news/"
    "merged_news.csv"
)

OUTPUT_DIR = (
    "data/processed/graph"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "news_entities.csv"
)

# ============================================
# ENTITY DICTIONARY
# ============================================

ENTITY_KEYWORDS = {

    # ========================================
    # STOCKS
    # ========================================

    "BBCA": [
        "bbca",
        "bca",
        "bank central asia"
    ],

    "BBRI": [
        "bbri",
        "bri",
        "bank rakyat indonesia"
    ],

    "BMRI": [
        "bmri",
        "bank mandiri"
    ],

    "BBNI": [
        "bbni",
        "bni"
    ],

    "TLKM": [
        "tlkm",
        "telkom"
    ],

    "EXCL": [
        "excl",
        "xl axiata"
    ],

    "ANTM": [
        "antm",
        "antam"
    ],

    "INCO": [
        "inco",
        "vale indonesia"
    ],

    "MDKA": [
        "mdka",
        "merdeka copper"
    ],

    "ADRO": [
        "adro",
        "adaro"
    ],

    "GOTO": [
        "goto",
        "gojek",
        "tokopedia"
    ],

    "BUKA": [
        "buka",
        "bukalapak"
    ],

    "ICBP": [
        "icbp",
        "indofood cbp"
    ],

    "INDF": [
        "indf",
        "indofood"
    ],

    "UNVR": [
        "unvr",
        "unilever indonesia"
    ],

    "PGAS": [
        "pgas",
        "perusahaan gas negara"
    ],

    "MEDC": [
        "medc",
        "medco"
    ],

    # ========================================
    # MACRO ENTITIES
    # ========================================

    "BANK_INDONESIA": [
        "bank indonesia",
        "bi rate",
        "suku bunga"
    ],

    "FED": [
        "federal reserve",
        "the fed",
        "fed"
    ],

    "INFLATION": [
        "inflasi",
        "inflation"
    ],

    "USD_IDR": [
        "rupiah",
        "usd",
        "dollar"
    ],

    "OIL": [
        "harga minyak",
        "oil price",
        "brent"
    ],

    "NICKEL": [
        "nikel",
        "nickel"
    ],

    "COAL": [
        "batu bara",
        "coal"
    ],

    "CPO": [
        "cpo",
        "palm oil"
    ],

    "GOLD": [
        "emas",
        "gold"
    ],

    "CHINA": [
        "china",
        "tiongkok"
    ],

    "RECESSION": [
        "resesi",
        "recession"
    ],

    "WAR": [
        "perang",
        "war",
        "russia",
        "ukraine"
    ]
}

# ============================================
# ENTITY EXTRACTION FUNCTION
# ============================================

def extract_entities(text):

    if pd.isna(text):

        return []

    text = str(text).lower()

    found_entities = []

    # ========================================
    # SEARCH ENTITY KEYWORDS
    # ========================================

    for entity, keywords in ENTITY_KEYWORDS.items():

        for keyword in keywords:

            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, text):

                found_entities.append(entity)

                break

    return list(set(found_entities))

# ============================================
# LOAD DATA
# ============================================

print("\n================================")
print("LOADING MERGED NEWS")
print("================================")

df = pd.read_csv(
    INPUT_PATH
)

print(f"Rows: {len(df)}")

# ============================================
# ENTITY EXTRACTION
# ============================================

print("\n================================")
print("EXTRACTING ENTITIES")
print("================================")

df['entities'] = df[
    'cleaned_headline'
].apply(extract_entities)

# ============================================
# ENTITY COUNT
# ============================================

df['entity_count'] = df[
    'entities'
].apply(len)

# ============================================
# REMOVE EMPTY ENTITY ROWS
# ============================================

before_rows = len(df)

df = df[
    df['entity_count'] > 0
]

after_rows = len(df)

print("\nRows before filtering:")

print(before_rows)

print("\nRows after filtering:")

print(after_rows)

# ============================================
# CONVERT ENTITY LIST TO STRING
# ============================================

df['entities'] = df[
    'entities'
].apply(

    lambda x: ", ".join(x)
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
print("ENTITY EXTRACTION FINISHED")
print("================================")

print(f"Final rows: {len(df)}")

print(f"\nSaved to:")

print(OUTPUT_PATH)

# ============================================
# TOP ENTITIES
# ============================================

print("\n================================")
print("TOP ENTITY FREQUENCY")
print("================================")

all_entities = []

for entity_str in df['entities']:

    split_entities = entity_str.split(",")

    split_entities = [

        x.strip()

        for x in split_entities
    ]

    all_entities.extend(split_entities)

entity_freq = pd.Series(
    all_entities
).value_counts()

print(entity_freq.head(20))

# ============================================
# SAMPLE
# ============================================

print("\n================================")
print("SAMPLE")
print("================================")

print(

    df[[
        'headline',
        'news_type',
        'entities'
    ]].head(10)
)