import os
import glob
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

from sklearn.model_selection import (
    train_test_split
)

from xgboost import XGBClassifier

# ============================================
# CONFIG
# ============================================

LABEL_PATH = (
    "data/processed/labels/"
    "ground_truth_labels.csv"
)

STOCK_DIR = (
    "data/processed/stocks"
)

# ============================================
# LOAD LABELS
# ============================================

print("\n================================")
print("LOADING LABELS")
print("================================")

labels_df = pd.read_csv(
    LABEL_PATH
)

# ============================================
# CLEAN LABELS
# ============================================

labels_df['stock'] = (
    labels_df['stock']
    .astype(str)
    .str.upper()
    .str.strip()
    .str.replace(".JK", "", regex=False)
)

labels_df['news_date'] = pd.to_datetime(
    labels_df['news_date'],
    errors='coerce'
)

labels_df['target'] = (
    labels_df['actual_label']
    .astype(int)
)

labels_df = labels_df.dropna(
    subset=[
        'news_date',
        'target'
    ]
)

print(f"Labels rows: {len(labels_df)}")

print("\nUnique label stocks:")
print(labels_df['stock'].unique())

# ============================================
# LOAD STOCK FILES
# ============================================

stock_files = glob.glob(
    os.path.join(
        STOCK_DIR,
        "*.csv"
    )
)

print(f"\nStock files found: {len(stock_files)}")

all_data = []

# ============================================
# PROCESS STOCK FILES
# ============================================

for file_path in stock_files:

    stock_name = (
        os.path.basename(file_path)
        .replace(".csv", "")
        .replace(".JK", "")
        .upper()
        .strip()
    )

    print("\n================================")
    print(f"PROCESSING {stock_name}")
    print("================================")

    # ========================================
    # LOAD STOCK DATA
    # ========================================

    df = pd.read_csv(file_path)

    print("\nColumns:")
    print(df.columns)

    # ========================================
    # DATE COLUMN
    # ========================================

    if 'Date' in df.columns:

        date_col = 'Date'

    elif 'date' in df.columns:

        date_col = 'date'

    else:

        print("Date column not found.")
        continue

    # ========================================
    # CLOSE COLUMN
    # ========================================

    if 'Close' in df.columns:

        close_col = 'Close'

    elif 'close' in df.columns:

        close_col = 'close'

    else:

        print("Close column not found.")
        continue

    # ========================================
    # VOLUME COLUMN
    # ========================================

    if 'Volume' in df.columns:

        volume_col = 'Volume'

    elif 'volume' in df.columns:

        volume_col = 'volume'

    else:

        print("Volume column not found.")
        continue

    # ========================================
    # DATE PARSING
    # ========================================

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors='coerce'
    )

    df = df.dropna(
        subset=[date_col]
    )

    # ========================================
    # SORT DATE
    # ========================================

    df = df.sort_values(
        by=date_col
    )

    # ========================================
    # FEATURE ENGINEERING
    # ========================================

    df['daily_return'] = (
        df[close_col]
        .pct_change()
    )

    df['volume_feature'] = np.log1p(
        df[volume_col]
    )

    df['volatility_7d'] = (
        df['daily_return']
        .rolling(7)
        .std()
    )

    df['momentum_7d'] = (
        df[close_col]
        .pct_change(7)
    )

    df['return_lag_1'] = (
        df['daily_return']
        .shift(1)
    )

    df['return_lag_3'] = (
        df['daily_return']
        .shift(3)
    )

    df['return_lag_5'] = (
        df['daily_return']
        .shift(5)
    )

    df['rolling_mean_7'] = (
        df['daily_return']
        .rolling(7)
        .mean()
    )

    df['rolling_std_14'] = (
        df['daily_return']
        .rolling(14)
        .std()
    )

    # ========================================
    # REMOVE NAN
    # ========================================

    df = df.dropna(
        subset=[
            'daily_return',
            'volume_feature',
            'volatility_7d',
            'momentum_7d',
            'return_lag_1',
            'return_lag_3',
            'return_lag_5',
            'rolling_mean_7',
            'rolling_std_14'
        ]
    )

    print(f"\nValid stock rows: {len(df)}")

    if len(df) == 0:

        continue

    # ========================================
    # FILTER LABELS
    # ========================================

    stock_labels = labels_df[
        labels_df['stock'] == stock_name
    ].copy()

    print(f"Matched labels: {len(stock_labels)}")

    if len(stock_labels) == 0:

        continue

    # ========================================
    # LOOP LABELS
    # ========================================

    matched_rows = 0

    for _, label_row in stock_labels.iterrows():

        news_date = label_row[
            'news_date'
        ]

        target = label_row[
            'target'
        ]

        # ====================================
        # FIND NEAREST DATE
        # ====================================

        df['date_diff'] = abs(
            (
                df[date_col]
                -
                news_date
            ).dt.days
        )

        nearest_idx = df[
            'date_diff'
        ].idxmin()

        nearest_row = df.loc[
            nearest_idx
        ]

        # ====================================
        # SAVE
        # ====================================

        all_data.append({

            'daily_return':
            nearest_row[
                'daily_return'
            ],

            'volume_feature':
            nearest_row[
                'volume_feature'
            ],

            'volatility_7d':
            nearest_row[
                'volatility_7d'
            ],

            'momentum_7d':
            nearest_row[
                'momentum_7d'
            ],

            'return_lag_1':
            nearest_row[
                'return_lag_1'
            ],

            'return_lag_3':
            nearest_row[
                'return_lag_3'
            ],

            'return_lag_5':
            nearest_row[
                'return_lag_5'
            ],

            'rolling_mean_7':
            nearest_row[
                'rolling_mean_7'
            ],

            'rolling_std_14':
            nearest_row[
                'rolling_std_14'
            ],

            'target':
            target
        })

        matched_rows += 1

    print(f"Final matched rows: {matched_rows}")

# ============================================
# FINAL DATAFRAME
# ============================================

final_df = pd.DataFrame(
    all_data
)

final_df = final_df.dropna()

print("\n================================")
print("FINAL DATAFRAME")
print("================================")

print(final_df.shape)

print("\nSample:")
print(final_df.head())

# ============================================
# CHECK EMPTY
# ============================================

if len(final_df) == 0:

    raise ValueError(
        "Final dataframe is empty."
    )

# ============================================
# FEATURES
# ============================================

X = final_df.drop(
    columns=['target']
)

y = final_df['target']

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = (

    train_test_split(

        X,
        y,

        test_size=0.2,

        random_state=42,

        stratify=y
    )
)

print("\n================================")
print("TRAIN TEST SPLIT")
print("================================")

print(f"Train size: {len(X_train)}")
print(f"Test size : {len(X_test)}")

# ============================================
# XGBOOST MODEL
# ============================================

print("\nTraining XGBoost...")

model = XGBClassifier(

    n_estimators=500,

    max_depth=6,

    learning_rate=0.03,

    subsample=0.8,

    colsample_bytree=0.8,

    gamma=1,

    min_child_weight=3,

    objective='binary:logistic',

    eval_metric='logloss',

    random_state=42,

    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

# ============================================
# PREDICTION
# ============================================

y_pred = model.predict(
    X_test
)

# ============================================
# METRICS
# ============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

# ============================================
# RESULTS
# ============================================

print("\n================================")
print("XGBOOST")
print("================================")

print(f"Accuracy          : {accuracy:.4f}")

print(f"Balanced Accuracy : {balanced_acc:.4f}")

print(f"Precision         : {precision:.4f}")

print(f"Recall            : {recall:.4f}")

print(f"F1 Score          : {f1:.4f}")

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ============================================
# FEATURE IMPORTANCE
# ============================================

importance_df = pd.DataFrame({

    'feature':
    X.columns,

    'importance':
    model.feature_importances_
})

importance_df = importance_df.sort_values(
    by='importance',
    ascending=False
)

print("\n================================")
print("FEATURE IMPORTANCE")
print("================================")

print(importance_df)

# ============================================
# SAVE IMPORTANCE
# ============================================

os.makedirs(
    "outputs/baselines",
    exist_ok=True
)

importance_df.to_csv(

    "outputs/baselines/"
    "xgboost_feature_importance.csv",

    index=False
)

print("\nSaved feature importance:")
print(
    "outputs/baselines/"
    "xgboost_feature_importance.csv"
)