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
    "data/raw/news"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_PATH = os.path.join(

    OUTPUT_DIR,

    "news_headlines.csv"
)

# ============================================
# STOCK QUERIES
# ============================================

STOCK_QUERIES = {

    # Banking

    "BBCA":
    "BBCA bank central asia saham",

    "BBRI":
    "BBRI bank rakyat indonesia saham",

    "BMRI":
    "BMRI bank mandiri saham",

    "BBNI":
    "BBNI bank negara indonesia saham",

    # Mining

    "ANTM":
    "ANTM antam nikel",

    "INCO":
    "INCO vale indonesia nikel",

    "MDKA":
    "MDKA merdeka copper gold",

    "ADRO":
    "ADRO adaro energy",

    # Technology

    "GOTO":
    "GOTO gojek tokopedia saham",

    "BUKA":
    "BUKA bukalapak saham",

    # Telco

    "TLKM":
    "TLKM telkom indonesia saham",

    "EXCL":
    "EXCL xl axiata saham",

    # Consumer

    "ICBP":
    "ICBP indofood cbp",

    "INDF":
    "INDF indofood",

    "UNVR":
    "UNVR unilever indonesia",

    # Energy

    "PGAS":
    "PGAS pergas",

    "MEDC":
    "MEDC medco energy"
}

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
# SCRAPE FUNCTION
# ============================================

def scrape_google_news(

    stock,

    query,

    start_date,

    end_date,

    max_articles=100
):

    print("\n================================")

    print(f"Scraping: {stock}")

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

    # ========================================
    # RESULTS
    # ========================================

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
            # SOURCE NAME
            # ====================================

            if isinstance(source, dict):

                source = source.get(
                    'title',
                    None
                )

            # ====================================
            # SAVE
            # ====================================

            results.append({

                "date":
                published,

                "headline":
                headline,

                "stock":
                stock,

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

def scrape_all_news():

    all_results = []

    # ========================================
    # SHOW RANGE
    # ========================================

    print("\n================================")

    print("SCRAPING DATE RANGE")

    print("================================")

    print(f"Start: {START_DATE.date()}")

    print(f"End  : {END_DATE.date()}")

    # ========================================
    # LOOP STOCKS
    # ========================================

    for stock, query in STOCK_QUERIES.items():

        current_start = START_DATE

        while current_start < END_DATE:

            current_end = (

                current_start

                +

                timedelta(days=WINDOW_DAYS)
            )

            try:

                results = scrape_google_news(

                    stock=stock,

                    query=query,

                    start_date=current_start,

                    end_date=current_end,

                    max_articles=100
                )

                all_results.extend(results)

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

        print("\nNo articles collected.")

        return

    # ========================================
    # CLEAN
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

    print("SCRAPING FINISHED")

    print("================================")

    print(f"Total articles: {len(df)}")

    print(f"\nSaved to:")

    print(OUTPUT_PATH)

    print("\nDate range:")

    print(df['date'].min())

    print(df['date'].max())

    print("\nStock distribution:")

    print(

        df['stock']
        .value_counts()
    )

    return df

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":

    scrape_all_news()