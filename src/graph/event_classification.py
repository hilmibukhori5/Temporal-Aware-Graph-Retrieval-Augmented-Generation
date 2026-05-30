import os
import pandas as pd

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "data/processed/graph/"
    "news_entities.csv"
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

    "news_events.csv"
)

# ============================================
# EVENT KEYWORDS
# ============================================

EVENT_PATTERNS = {

    # ========================================
    # POSITIVE EVENTS
    # ========================================

    "positive": [

        "naik",

        "melonjak",

        "bullish",

        "menguat",

        "laba naik",

        "permintaan meningkat",

        "insentif",

        "stimulus",

        "ekspansi",

        "rebound",

        "surplus",

        "record high",

        "all time high",

        "kenaikan",

        "growth"
    ],

    # ========================================
    # NEGATIVE EVENTS
    # ========================================

    "negative": [

        "turun",

        "melemah",

        "anjlok",

        "bearish",

        "rugi",

        "penurunan",

        "krisis",

        "inflasi tinggi",

        "resesi",

        "defisit",

        "gagal",

        "default",

        "shutdown",

        "pemutusan hubungan kerja",

        "phk"
    ]
}

# ============================================
# EVENT TYPE TAXONOMY
# ============================================

EVENT_TYPES = {

    # ========================================
    # INTEREST RATE
    # ========================================

    "interest_rate": [

        "bi rate",

        "suku bunga",

        "fed",

        "federal reserve",

        "rate hike",

        "rate cut"
    ],

    # ========================================
    # INFLATION
    # ========================================

    "inflation": [

        "inflasi",

        "inflation",

        "cpi"
    ],

    # ========================================
    # COMMODITY
    # ========================================

    "commodity": [

        "nikel",

        "nickel",

        "oil",

        "minyak",

        "coal",

        "batu bara",

        "emas",

        "gold",

        "cpo"
    ],

    # ========================================
    # EARNINGS
    # ========================================

    "earnings": [

        "laba",

        "profit",

        "earning",

        "pendapatan",

        "revenue"
    ],

    # ========================================
    # REGULATION
    # ========================================

    "regulation": [

        "regulasi",

        "aturan",

        "kebijakan",

        "insentif",

        "subsidi"
    ],

    # ========================================
    # GEOPOLITICS
    # ========================================

    "geopolitics": [

        "perang",

        "war",

        "russia",

        "ukraine",

        "middle east"
    ],

    # ========================================
    # TECHNOLOGY
    # ========================================

    "technology": [

        "ai",

        "artificial intelligence",

        "digitalisasi",

        "cloud",

        "data center"
    ],

    # ========================================
    # ECONOMY
    # ========================================

    "economy": [

        "resesi",

        "gdp",

        "ekonomi",

        "pertumbuhan ekonomi"
    ]
}

# ============================================
# SENTIMENT CLASSIFICATION
# ============================================

def classify_sentiment(text):

    if pd.isna(text):

        return "neutral"

    text = str(text).lower()

    positive_score = 0

    negative_score = 0

    # ========================================
    # POSITIVE MATCH
    # ========================================

    for keyword in EVENT_PATTERNS['positive']:

        if keyword in text:

            positive_score += 1

    # ========================================
    # NEGATIVE MATCH
    # ========================================

    for keyword in EVENT_PATTERNS['negative']:

        if keyword in text:

            negative_score += 1

    # ========================================
    # DECISION
    # ========================================

    if positive_score > negative_score:

        return "positive"

    elif negative_score > positive_score:

        return "negative"

    else:

        return "neutral"

# ============================================
# EVENT TYPE CLASSIFICATION
# ============================================

def classify_event_type(text):

    if pd.isna(text):

        return "other"

    text = str(text).lower()

    detected_types = []

    # ========================================
    # SEARCH EVENT TYPES
    # ========================================

    for event_type, keywords in EVENT_TYPES.items():

        for keyword in keywords:

            if keyword in text:

                detected_types.append(
                    event_type
                )

                break

    # ========================================
    # OUTPUT
    # ========================================

    if len(detected_types) == 0:

        return "other"

    return ", ".join(
        list(set(detected_types))
    )

# ============================================
# LOAD DATA
# ============================================

print("\n================================")
print("LOADING ENTITY DATA")
print("================================")

df = pd.read_csv(
    INPUT_PATH
)

print(f"Rows: {len(df)}")

# ============================================
# SENTIMENT CLASSIFICATION
# ============================================

print("\n================================")
print("CLASSIFYING SENTIMENT")
print("================================")

df['event_sentiment'] = df[
    'cleaned_headline'
].apply(classify_sentiment)

# ============================================
# EVENT TYPE CLASSIFICATION
# ============================================

print("\n================================")
print("CLASSIFYING EVENT TYPES")
print("================================")

df['event_type'] = df[
    'cleaned_headline'
].apply(classify_event_type)

# ============================================
# SENTIMENT SCORE
# ============================================

sentiment_mapping = {

    "positive": 1,

    "neutral": 0,

    "negative": -1
}

df['sentiment_score'] = df[
    'event_sentiment'
].map(sentiment_mapping)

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
print("EVENT CLASSIFICATION FINISHED")
print("================================")

print(f"Rows: {len(df)}")

print(f"\nSaved to:")

print(OUTPUT_PATH)

# ============================================
# SENTIMENT DISTRIBUTION
# ============================================

print("\n================================")
print("SENTIMENT DISTRIBUTION")
print("================================")

print(

    df['event_sentiment']
    .value_counts()
)

# ============================================
# EVENT TYPE DISTRIBUTION
# ============================================

print("\n================================")
print("EVENT TYPE DISTRIBUTION")
print("================================")

print(

    df['event_type']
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
        'headline',
        'event_sentiment',
        'event_type',
        'entities'
    ]].head(10)
)