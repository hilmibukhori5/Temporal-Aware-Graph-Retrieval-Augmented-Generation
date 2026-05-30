import math
import pandas as pd

from datetime import datetime

# ============================================
# DEFAULT CONFIG
# ============================================

DEFAULT_LAMBDA = 0.01

# ============================================
# COMPUTE DAYS OLD
# ============================================

def compute_days_old(

    timestamp,

    reference_time=None
):

    # ========================================
    # REFERENCE TIME
    # ========================================

    if reference_time is None:

        reference_time = pd.Timestamp.now()

    else:

        reference_time = pd.to_datetime(

            reference_time,

            errors='coerce'
        )

    # ========================================
    # CONVERT TIMESTAMP
    # ========================================

    timestamp = pd.to_datetime(

        timestamp,

        errors='coerce'
    )

    # ========================================
    # INVALID DATE
    # ========================================

    if pd.isna(timestamp):

        return None

    # ========================================
    # DAYS DIFFERENCE
    # ========================================

    days_old = (

        reference_time - timestamp
    ).days

    return max(days_old, 0)

# ============================================
# TEMPORAL DECAY
# ============================================

def temporal_decay(

    days_old,

    lambda_decay=DEFAULT_LAMBDA
):

    # ========================================
    # INVALID INPUT
    # ========================================

    if days_old is None:

        return 0.0

    # ========================================
    # EXPONENTIAL DECAY
    # ========================================

    weight = math.exp(

        -lambda_decay * days_old
    )

    return float(weight)

# ============================================
# COMBINED FUNCTION
# ============================================

def compute_temporal_weight(

    timestamp,

    lambda_decay=DEFAULT_LAMBDA,

    reference_time=None
):

    # ========================================
    # GET DAYS OLD
    # ========================================

    days_old = compute_days_old(

        timestamp,

        reference_time
    )

    # ========================================
    # GET TEMPORAL WEIGHT
    # ========================================

    weight = temporal_decay(

        days_old,

        lambda_decay
    )

    return {

        "days_old": days_old,

        "temporal_weight": weight
    }

# ============================================
# BATCH VERSION
# ============================================

def add_temporal_weights(

    df,

    date_column='date',

    lambda_decay=DEFAULT_LAMBDA
):

    # ========================================
    # COPY DATAFRAME
    # ========================================

    df = df.copy()

    # ========================================
    # DAYS OLD
    # ========================================

    df['days_old'] = df[
        date_column
    ].apply(

        lambda x:

        compute_days_old(
            x
        )
    )

    # ========================================
    # TEMPORAL WEIGHT
    # ========================================

    df['temporal_weight'] = df[
        'days_old'
    ].apply(

        lambda x:

        temporal_decay(

            x,

            lambda_decay
        )
    )

    return df

# ============================================
# TEST
# ============================================

if __name__ == "__main__":

    print("\n================================")
    print("TEMPORAL WEIGHTING TEST")
    print("================================")

    sample_dates = [

        "2026-05-26",

        "2026-05-20",

        "2026-04-01",

        "2025-01-01",

        "2023-01-01"
    ]

    for sample_date in sample_dates:

        result = compute_temporal_weight(

            timestamp=sample_date,

            lambda_decay=0.01
        )

        print("\n----------------------------")

        print(f"Date            : {sample_date}")

        print(
            f"Days Old       : "
            f"{result['days_old']}"
        )

        print(
            f"Temporal Weight: "
            f"{result['temporal_weight']:.6f}"
        )

    print("\n================================")
    print("DECAY EXAMPLES")
    print("================================")

    examples = [

        1,
        7,
        30,
        90,
        365
    ]

    for d in examples:

        weight = temporal_decay(d)

        print(

            f"Days: {d:<5}"

            f"Weight: {weight:.6f}"
        )