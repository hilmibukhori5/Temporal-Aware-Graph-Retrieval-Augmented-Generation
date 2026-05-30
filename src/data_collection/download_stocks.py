import os
import yfinance as yf
import pandas as pd

# ============================================
# CONFIG
# ============================================

OUTPUT_DIR = (
    "data/processed/stocks"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ============================================
# STOCK LIST
# ============================================

STOCKS = {

    # Banking

    "BBCA.JK": "BBCA",

    "BBRI.JK": "BBRI",

    "BMRI.JK": "BMRI",

    "BBNI.JK": "BBNI",

    # Telco

    "TLKM.JK": "TLKM",

    "EXCL.JK": "EXCL",

    # Mining

    "ANTM.JK": "ANTM",

    "INCO.JK": "INCO",

    "MDKA.JK": "MDKA",

    "ADRO.JK": "ADRO",

    # Tech

    "GOTO.JK": "GOTO",

    "BUKA.JK": "BUKA",

    # Consumer

    "ICBP.JK": "ICBP",

    "INDF.JK": "INDF",

    "UNVR.JK": "UNVR",

    # Property

    "BSDE.JK": "BSDE",

    "CTRA.JK": "CTRA",

    # Energy

    "PGAS.JK": "PGAS",

    "MEDC.JK": "MEDC"
}

# ============================================
# DOWNLOAD CONFIG
# ============================================

START_DATE = "2023-01-01"

END_DATE = "2026-05-27"

# ============================================
# DOWNLOAD LOOP
# ============================================

for ticker, stock_code in STOCKS.items():

    try:

        print("\n================================")
        print(f"Downloading {ticker}")
        print("================================")

        df = yf.download(

            ticker,

            start=START_DATE,

            end=END_DATE,

            auto_adjust=True
        )

        # ============================================
        # FLATTEN MULTIINDEX COLUMNS
        # ============================================

        if isinstance(
            df.columns,
            pd.MultiIndex
        ):

            df.columns = [

                col[0].lower()

                for col in df.columns
            ]

        if len(df) == 0:

            print("No data.")

            continue

        # ====================================
        # RESET INDEX
        # ====================================

        df.reset_index(inplace=True)

        # ====================================
        # LOWERCASE COLUMNS
        # ====================================

        df.columns = [

            str(col).lower()

            for col in df.columns
        ]
        df = df.reset_index()
        # ====================================
        # SAVE
        # ====================================

        output_path = os.path.join(

            OUTPUT_DIR,

            f"{stock_code}.csv"
        )

        df.to_csv(

            output_path,

            index=False
        )

        print(f"Saved: {output_path}")

        print(f"Rows : {len(df)}")

    except Exception as e:

        print(f"Error downloading {ticker}")

        print(e)

print("\n================================")
print("DOWNLOAD FINISHED")
print("================================")