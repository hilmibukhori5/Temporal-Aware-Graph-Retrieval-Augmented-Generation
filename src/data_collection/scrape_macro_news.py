import os
import time
import feedparser
import pandas as pd

from datetime import datetime
from datetime import timedelta

from urllib.parse import quote

# ============================================
# CONFIG
# ============================================

OUTPUT_DIR = (
    "data/raw/macro_news"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "macro_news.csv"
)

# ============================================
# DATE CONFIG
# ============================================

START_DATE = datetime(
    2023,
    1,
    1
)

END_DATE = datetime.now()

WINDOW_DAYS = 30

# ============================================
# MACRO QUERIES
# ============================================

MACRO_QUERIES = {

    # Indonesia Economy

    "BI_RATE":
    "Bank Indonesia BI rate suku bunga",

    "INFLATION":
    "inflasi Indonesia",

    "USD_IDR":
    "rupiah terhadap dollar",

    # Global Economy

    "FED":
    "Federal Reserve interest rate",

    "US_INFLATION":
    "US inflation",

    "RECESSION":
    "global recession",

    # Commodities

    "OIL_PRICE":
    "harga minyak dunia",

    "NICKEL_PRICE":
    "harga nikel dunia",

    "COAL_PRICE":
    "harga batu bara",

    "CPO_PRICE":
    "harga crude palm oil",

    "GOLD_PRICE":
    "harga emas dunia",

    # China

    "CHINA_ECONOMY":
    "China economy slowdown",

    # Geopolitics

    "WAR":
    "Russia Ukraine war economy",

    "MIDDLE_EAST":
    "Middle East conflict oil price"
}

# ============================================
# SCRAPE FUNCTION
# ============================================

def scrape_macro_news(

    topic,

    query,

    start_date,

    end_date,

    max_articles=100
):

    print("\n================================")

    print(f"Scraping Topic: {topic}")

    print(
        f"Window: "
        f"{start_date.date()} "
        f"-> "
        f"{end_date.date()}"
    )

    print("================================")

    # ========================================
    # ENCODE QUERY
    # ========================================

    encoded_query = quote(query)

    # ========================================
    # RSS URL
    # ========================================

    rss_url = (

        f"https://news.google.com/rss/search?"

        f"q={encoded_query}"

        f"+after:{start_date.date()}"

        f"+before:{end_date.date()}"

        f"&hl=id"

        f"&gl=ID"

        f"&ceid=ID:id"
    )

    # ========================================
    # PARSE RSS
    # ========================================

    feed = feedparser.parse(
        rss_url
    )

    results = []

    entries = feed.entries[:max_articles]

    print(f"Articles found: {len(entries)}")

    # ========================================
    # PROCESS ENTRIES
    # ========================================

    for entry in entries:

        try:

            headline = getattr(
                entry,
                'title',
                None
            )

            published = getattr(
                entry,
                'published',
                None
            )

            link = getattr(
                entry,
                'link',
                None
            )

            source = getattr(
                entry,
                'source',
                {}
            )

            # ====================================
            # SOURCE TITLE
            # ====================================

            if isinstance(source, dict):

                source = source.get(
                    'title',
                    None
                )

            # ====================================
            # SAVE RESULT
            # ====================================

            results.append({

                "topic":
                topic,

                "date":
                published,

                "headline":
                headline,

                "source":
                source,

                "link":
                link
            })

        except Exception as e:

            print(f"Parsing error: {e}")

    return results

# ============================================
# MAIN SCRAPER
# ============================================

def scrape_all_macro_news():

    all_results = []

    # ========================================
    # SHOW RANGE
    # ========================================

    print("\n================================")

    print("MACRO NEWS DATE RANGE")

    print("================================")

    print(f"Start: {START_DATE.date()}")

    print(f"End  : {END_DATE.date()}")

    # ========================================
    # LOOP TOPICS
    # ========================================

    for topic, query in MACRO_QUERIES.items():

        current_start = START_DATE

        while current_start < END_DATE:

            current_end = (

                current_start

                +

                timedelta(days=WINDOW_DAYS)
            )

            try:

                data = scrape_macro_news(

                    topic=topic,

                    query=query,

                    start_date=current_start,

                    end_date=current_end,

                    max_articles=100
                )

                all_results.extend(data)

                # ====================================
                # DELAY
                # ====================================

                time.sleep(2)

            except Exception as e:

                print(f"Scraping error: {e}")

            # ====================================
            # NEXT WINDOW
            # ====================================

            current_start = current_end

    # ========================================
    # CREATE DATAFRAME
    # ========================================

    df = pd.DataFrame(
        all_results
    )

    # ========================================
    # EMPTY CHECK
    # ========================================

    if len(df) == 0:

        print("\nNo macro news collected.")

        return

    # ========================================
    # CLEAN DATA
    # ========================================

    df.drop_duplicates(
        inplace=True
    )

    df.dropna(

        subset=['headline'],

        inplace=True
    )

    # ========================================
    # DATE PARSING
    # ========================================

    df['date'] = pd.to_datetime(

        df['date'],

        errors='coerce'
    )

    # ========================================
    # SORT
    # ========================================

    df.sort_values(

        by='date',

        inplace=True
    )

    # ========================================
    # SAVE
    # ========================================

    df.to_csv(

        OUTPUT_PATH,

        index=False
    )

    # ========================================
    # SUMMARY
    # ========================================

    print("\n================================")

    print("MACRO SCRAPING FINISHED")

    print("================================")

    print(f"Total articles: {len(df)}")

    print(f"\nSaved to:")

    print(OUTPUT_PATH)

    print("\nDate range:")

    print(df['date'].min())

    print(df['date'].max())

    print("\nTopic distribution:")

    print(

        df['topic']
        .value_counts()
    )

    return df

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":

    scrape_all_macro_news()