# import os
# import pandas as pd

# from src.llm.inference import (
#     run_reasoning_pipeline
# )

# # ============================================
# # CONFIG
# # ============================================

# GROUND_TRUTH_PATH = (
#     "data/processed/labels/"
#     "ground_truth_labels.csv"
# )

# OUTPUT_DIR = (
#     "outputs/evaluation"
# )

# os.makedirs(
#     OUTPUT_DIR,
#     exist_ok=True
# )

# OUTPUT_PATH = os.path.join(

#     OUTPUT_DIR,

#     "prediction_results.csv"
# )

# # ============================================
# # LOAD GROUND TRUTH
# # ============================================

# print("\nLoading ground truth labels...")

# df = pd.read_csv(
#     GROUND_TRUTH_PATH
# )

# print(f"Rows: {len(df)}")

# # ============================================
# # REMOVE MISSING
# # ============================================

# df.dropna(inplace=True)

# # ============================================
# # SAMPLE
# # ============================================

# # increase later

# df = df.sample(
#     20,
#     random_state=42
# )

# print(f"\nUsing samples: {len(df)}")

# # ============================================
# # RESULTS
# # ============================================

# results = []

# # ============================================
# # LOOP
# # ============================================

# for idx, row in df.iterrows():

#     try:

#         print("\n================================")
#         print(f"PROCESSING {idx+1}")
#         print("================================")

#         stock = row['stock']

#         query = row['headline']

#         actual = row['actual_label']

#         print(f"Stock : {stock}")

#         print(f"Actual: {actual}")

#         print(f"Query : {query}")

#         # ====================================
#         # RUN GRAPHRAG
#         # ====================================

#         response = run_reasoning_pipeline(

#             stock=stock,

#             query=query
#         )

#         response_lower = response.lower()

#         # ====================================
#         # PARSE PREDICTION
#         # ====================================

#         if "up" in response_lower:

#             predicted = 1

#         elif "down" in response_lower:

#             predicted = 0

#         else:

#             print("Prediction not detected.")

#             continue

#         # ====================================
#         # SAVE
#         # ====================================

#         results.append({

#             "stock": stock,

#             "query": query,

#             "actual": actual,

#             "predicted": predicted,

#             "llm_response": response
#         })

#         print("\nPrediction saved.")

#     except Exception as e:

#         print(f"\nError: {e}")

# # ============================================
# # SAVE CSV
# # ============================================

# results_df = pd.DataFrame(results)

# results_df.to_csv(

#     OUTPUT_PATH,

#     index=False
# )

# # ============================================
# # SUMMARY
# # ============================================

# print("\n================================")
# print("GENERATION FINISHED")
# print("================================")

# print(f"Total predictions: {len(results_df)}")

# print(f"\nSaved to:")

# print(OUTPUT_PATH)

# print("\nSample:")

# print(results_df.head())


import os
import pandas as pd

from src.llm.inference import (
    run_reasoning_pipeline
)

# ============================================
# CONFIG
# ============================================

LABEL_PATH = (
    "data/processed/labels/"
    "ground_truth_labels.csv"
)

OUTPUT_PATH = (
    "outputs/evaluation/"
    "prediction_results.csv"
)

# ============================================
# LOAD LABELS
# ============================================

print("\n================================")
print("LOADING LABELS")
print("================================")

df = pd.read_csv(
    LABEL_PATH
)

# ============================================
# CLEAN
# ============================================

df = df.dropna(
    subset=[
        'headline',
        'stock',
        'actual_label'
    ]
)

df['stock'] = (
    df['stock']
    .astype(str)
    .str.upper()
)

# ============================================
# SAMPLE
# ============================================

# sementara kecil dulu
# nanti bisa dibesarkan

df = df.sample(

    n=200,

    random_state=42
)

print(f"Evaluation rows: {len(df)}")

# ============================================
# RESULT STORAGE
# ============================================

results = []

# ============================================
# LOOP
# ============================================

for idx, row in df.iterrows():

    stock = row['stock']

    query = row['headline']

    actual = int(
        row['actual_label']
    )

    print("\n================================")
    print(f"RUNNING {stock}")
    print("================================")

    print(f"Query: {query}")

    try:

        # ====================================
        # RUN TEMPORAL GRAPHRAG
        # ====================================

        output = run_reasoning_pipeline(

            stock=stock,

            query=query
        )

        # ====================================
        # STRUCTURED OUTPUT
        # ====================================

        prediction = output[
            'prediction'
        ]

        response = output[
            'response'
        ]

        # ====================================
        # SKIP INVALID
        # ====================================

        if prediction is None:

            print(
                "Prediction invalid."
            )

            continue

        # ====================================
        # SAVE
        # ====================================

        results.append({

            'stock':
            stock,

            'query':
            query,

            'actual':
            actual,

            'predicted':
            prediction,

            'llm_response':
            response
        })

        print(
            f"Prediction: {prediction}"
        )

    except Exception as e:

        print(f"\nError: {e}")

# ============================================
# SAVE RESULTS
# ============================================

results_df = pd.DataFrame(
    results
)

os.makedirs(
    "outputs/evaluation",
    exist_ok=True
)

results_df.to_csv(

    OUTPUT_PATH,

    index=False
)

# ============================================
# FINAL
# ============================================

print("\n================================")
print("GENERATION FINISHED")
print("================================")

print(
    f"Total predictions: "
    f"{len(results_df)}"
)

print("\nSaved to:")
print(OUTPUT_PATH)

print("\nSample:")

print(results_df.head())