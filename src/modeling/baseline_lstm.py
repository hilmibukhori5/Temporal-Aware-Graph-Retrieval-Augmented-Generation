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

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.model_selection import (
    train_test_split
)

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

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

SEQUENCE_LENGTH = 10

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

all_sequences = []
all_targets = []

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

    df = df.dropna()

    print(f"\nValid stock rows: {len(df)}")

    if len(df) < SEQUENCE_LENGTH:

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
    # FEATURE COLUMNS
    # ========================================

    feature_cols = [

        'daily_return',
        'volume_feature',
        'volatility_7d',
        'momentum_7d',
        'rolling_mean_7',
        'rolling_std_14'
    ]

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

        # ====================================
        # SEQUENCE WINDOW
        # ====================================

        start_idx = (
            nearest_idx
            -
            SEQUENCE_LENGTH
        )

        end_idx = nearest_idx

        if start_idx < 0:

            continue

        sequence_df = df.iloc[
            start_idx:end_idx
        ]

        if len(sequence_df) != SEQUENCE_LENGTH:

            continue

        sequence = sequence_df[
            feature_cols
        ].values

        all_sequences.append(
            sequence
        )

        all_targets.append(
            target
        )

        matched_rows += 1

    print(f"Final matched rows: {matched_rows}")

# ============================================
# FINAL ARRAYS
# ============================================

X = np.array(
    all_sequences
)

y = np.array(
    all_targets
)

print("\n================================")
print("FINAL DATASET")
print("================================")

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# ============================================
# CHECK EMPTY
# ============================================

if len(X) == 0:

    raise ValueError(
        "Final dataset is empty."
    )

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
# SCALING
# ============================================

num_features = X.shape[2]

scaler = StandardScaler()

X_train_2d = X_train.reshape(
    -1,
    num_features
)

X_test_2d = X_test.reshape(
    -1,
    num_features
)

X_train_scaled = scaler.fit_transform(
    X_train_2d
)

X_test_scaled = scaler.transform(
    X_test_2d
)

X_train = X_train_scaled.reshape(
    X_train.shape
)

X_test = X_test_scaled.reshape(
    X_test.shape
)

# ============================================
# BUILD LSTM MODEL
# ============================================

print("\nBuilding LSTM model...")

model = Sequential([

    LSTM(

        64,

        return_sequences=True,

        input_shape=(
            SEQUENCE_LENGTH,
            num_features
        )
    ),

    Dropout(0.2),

    LSTM(32),

    Dropout(0.2),

    Dense(
        16,
        activation='relu'
    ),

    Dense(
        1,
        activation='sigmoid'
    )
])

# ============================================
# COMPILE
# ============================================

model.compile(

    optimizer='adam',

    loss='binary_crossentropy',

    metrics=['accuracy']
)

# ============================================
# EARLY STOPPING
# ============================================

early_stop = EarlyStopping(

    monitor='val_loss',

    patience=5,

    restore_best_weights=True
)

# ============================================
# TRAINING
# ============================================

print("\nTraining LSTM...")

history = model.fit(

    X_train,
    y_train,

    validation_split=0.2,

    epochs=50,

    batch_size=32,

    callbacks=[early_stop],

    verbose=1
)

# ============================================
# PREDICTION
# ============================================

y_prob = model.predict(
    X_test
)

y_pred = (
    y_prob > 0.5
).astype(int)

y_pred = y_pred.flatten()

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
print("LSTM")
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
# SAVE MODEL
# ============================================

os.makedirs(
    "outputs/baselines",
    exist_ok=True
)

model.save(

    "outputs/baselines/"
    "lstm_model.h5"
)

print("\nSaved model:")
print(
    "outputs/baselines/"
    "lstm_model.h5"
)