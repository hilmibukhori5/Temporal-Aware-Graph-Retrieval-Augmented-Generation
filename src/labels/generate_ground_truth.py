import os
import numpy as np
import pandas as pd

# ============================================
# CONFIG
# ============================================

NEWS_PATH = (
    "data/processed/graph/news_events.csv"
)

STOCK_DIR = (
    "data/processed/stocks"
)

OUTPUT_DIR = (
    "data/processed/labels"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "ground_truth_labels.csv"
)

# ============================================
# LOAD NEWS
# ============================================

print("\nLoading news data...")

news_df = pd.read_csv(
    NEWS_PATH
)

print(f"News rows: {len(news_df)}")

# ============================================
# DATE PARSING
# ============================================

news_df['date'] = pd.to_datetime(
    news_df['date'],
    errors='coerce'
)

news_df['news_date'] = (
    news_df['date']
    .dt.date
)

# ============================================
# RESULTS
# ============================================

results = []

# ============================================
# PROCESS EACH STOCK
# ============================================

stocks = [

    stock

    for stock in news_df['stock'].unique()

    if stock in [

        'BBCA',
        'BBRI',
        'BMRI',
        'BBNI',
        'TLKM',
        'GOTO',
        'ANTM',
        'INCO',
        'MDKA',
        'ADRO',
        'ICBP',
        'INDF',
        'UNVR',
        'EXCL',
        'BUKA',
        'MEDC'
    ]
]

print("\nStocks found:")

print(stocks)

for stock in stocks:

    try:

        print("\n================================")
        print(f"PROCESSING {stock}")
        print("================================")

        # ====================================
        # LOAD STOCK DATA
        # ====================================

        stock_path = os.path.join(
            STOCK_DIR,
            f"{stock}.csv"
        )

        stock_df = pd.read_csv(
            stock_path
        )

        # ====================================
        # DETECT DATE COLUMN
        # ====================================

        possible_date_cols = [

            'Date',

            'date',

            'Datetime',

            'datetime'
        ]

        date_col = None

        for col in possible_date_cols:

            if col in stock_df.columns:

                date_col = col

                break

        if date_col is None:

            print(
                f"No date column found: {stock}"
            )

            continue

        # ====================================
        # PARSE DATE
        # ====================================

        stock_df[date_col] = pd.to_datetime(
            stock_df[date_col]
        )

        stock_df['trading_date'] = (
            stock_df[date_col]
            .dt.date
        )

        # ====================================
        # SORT
        # ====================================

        stock_df.sort_values(

            by=date_col,

            inplace=True
        )

        # ====================================
        # DETECT CLOSE COLUMN
        # ====================================

        possible_close_cols = [

            'Close',

            'close',

            'Adj Close'
        ]

        close_col = None

        for col in possible_close_cols:

            if col in stock_df.columns:

                close_col = col

                break

        if close_col is None:

            print(
                f"No close column found: {stock}"
            )

            continue

        # ====================================
        # CALCULATE NEXT DAY RETURN
        # ====================================

        stock_df['future_return'] = (

            stock_df[close_col]
            .shift(-1)

            /

            stock_df[close_col]

            - 1
        )

        # ====================================
        # CREATE LABEL
        # ====================================

        stock_df['actual_label'] = np.where(

            stock_df['future_return'] > 0,

            1,

            0
        )

        # ====================================
        # GET NEWS FOR STOCK
        # ====================================

        stock_news = news_df[
            news_df['stock'] == stock
        ]

        # ====================================
        # MATCH NEWS TO STOCK DATE
        # ====================================

        for _, news_row in stock_news.iterrows():

            news_date = news_row['news_date']

            matched_row = stock_df[
                stock_df['trading_date']
                > news_date
            ]

            if len(matched_row) == 0:

                continue

            matched_row = matched_row.iloc[0]

            results.append({

                "stock":
                stock,

                "headline":
                news_row['headline'],

                "news_date":
                news_date,

                "trading_date":
                matched_row['trading_date'],

                "future_return":
                matched_row['future_return'],

                "actual_label":
                matched_row['actual_label']
            })

    except Exception as e:

        print(f"Error processing {stock}: {e}")

# ============================================
# SAVE RESULTS
# ============================================

results_df = pd.DataFrame(results)

results_df.dropna(inplace=True)

results_df.to_csv(

    OUTPUT_PATH,

    index=False
)

# ============================================
# SUMMARY
# ============================================

print("\n================================")
print("GROUND TRUTH GENERATION FINISHED")
print("================================")

print(f"Rows: {len(results_df)}")

print(f"\nSaved to:")

print(OUTPUT_PATH)

print("\nSample:")

print(results_df.head())