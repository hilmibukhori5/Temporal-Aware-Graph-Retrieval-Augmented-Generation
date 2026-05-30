import pandas as pd
import numpy as np

from sentence_transformers import (
    SentenceTransformer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from src.retrieval.temporal_weighting import (
    compute_temporal_weight
)

# ============================================
# LOAD EMBEDDING MODEL
# ============================================

model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

# ============================================
# PATHS
# ============================================

NEWS_PATH = (
    "data/processed/news/"
    "merged_news.csv"
)

EMBEDDING_PATH = (
    "data/processed/news_embeddings/"
    "news_embeddings.csv"
)

# ============================================
# EVENT IMPORTANCE
# ============================================

EVENT_WEIGHTS = {

    'fed': 1.2,

    'interest_rate': 1.2,

    'inflation': 1.15,

    'earnings': 1.3,

    'commodity': 1.2,

    'geopolitics': 1.1,

    'economy': 1.1,

    'partnership': 1.2,

    'acquisition': 1.15,

    'default': 1.25,

    'lawsuit': 1.1,

    'rumor': 0.9,

    'technical': 0.95,

    'unknown': 1.0
}

# ============================================
# SENTIMENT WEIGHT
# ============================================

def sentiment_weight(
    sentiment
):

    sentiment = str(
        sentiment
    ).lower()

    if sentiment == 'positive':

        return 1.2

    elif sentiment == 'negative':

        return 1.1

    else:

        return 1.0

# ============================================
# EVENT TYPE WEIGHT
# ============================================

def event_type_weight(
    event_type
):

    event_type = str(
        event_type
    ).lower()

    return EVENT_WEIGHTS.get(
        event_type,
        1.0
    )

# ============================================
# MACRO WEIGHT
# ============================================

def macro_weight(
    stock_type
):

    stock_type = str(
        stock_type
    ).upper()

    if stock_type == 'MACRO':

        return 1.3

    return 1.0

# ============================================
# BUILD CONTEXT
# ============================================

def build_context(

    stock,

    query,

    top_k=10,

    current_date="2026-05-27",

    radius=2
):

    # ========================================
    # LOAD NEWS
    # ========================================

    news_df = pd.read_csv(
        NEWS_PATH
    )

    # ========================================
    # FILTER STOCK + MACRO
    # ========================================

    news_df = news_df[

        (
            news_df['stock']
            == stock
        )

        |

        (
            news_df['stock']
            == 'MACRO'
        )
    ]

    news_df = news_df.reset_index(
        drop=True
    )

    print(
        f"\nFiltered news: {len(news_df)}"
    )

    # ========================================
    # LOAD EMBEDDINGS
    # ========================================

    # ========================================
    # LOAD EMBEDDING CSV
    # ========================================

    embedding_df = pd.read_csv(
        EMBEDDING_PATH
    )

    # ========================================
    # FILTER SAME AS NEWS
    # ========================================

    embedding_df = embedding_df[

        (
            embedding_df['stock']
            == stock
        )

        |

        (
            embedding_df['stock']
            == 'MACRO'
        )
    ]

    embedding_df = embedding_df.reset_index(
        drop=True
    )

    # ========================================
    # EMBEDDING COLUMNS
    # ========================================

    embedding_cols = [

        col

        for col in embedding_df.columns

        if col.startswith("embedding_")
    ]

    # ========================================
    # BUILD EMBEDDING MATRIX
    # ========================================

    embeddings = embedding_df[
        embedding_cols
    ].values.astype(float)

    print(
        f"\nEmbedding shape: "
        f"{embeddings.shape}"
    )

    # ========================================
    # ONLY EMBEDDING COLUMNS
    # ========================================

    embedding_cols = [

        col

        for col in embedding_df.columns

        if col.startswith("embedding_")
    ]

    # ========================================
    # BUILD EMBEDDING MATRIX
    # ========================================

    embeddings = embedding_df[
        embedding_cols
    ].astype(np.float32).values

    print(
        f"\nEmbedding shape: "
        f"{embeddings.shape}"
    )

    # ========================================
    # QUERY EMBEDDING
    # ========================================

    query_embedding = model.encode(
        [query]
    )

    # ========================================
    # SIMILARITY
    # ========================================

    similarity_scores = cosine_similarity(

        query_embedding,

        embeddings
    )[0]

    # ========================================
    # FINAL SCORING
    # ========================================

    final_scores = []

    max_rows = min(

        len(news_df),

        len(similarity_scores)
    )

    for idx in range(max_rows):

        row = news_df.iloc[idx]

        # ====================================
        # SIMILARITY
        # ====================================

        similarity_score = float(
            similarity_scores[idx]
        )

        # ====================================
        # TEMPORAL
        # ====================================

        temp_result = compute_temporal_weight(

            timestamp=row['date'],

            lambda_decay=0.03,

            reference_time=current_date
        )

        temp_score = temp_result[
            'temporal_weight'
        ]

        # ====================================
        # SENTIMENT
        # ====================================

        sent_score = sentiment_weight(

            row.get(
                'sentiment',
                'neutral'
            )
        )

        # ====================================
        # EVENT TYPE
        # ====================================

        evt_score = event_type_weight(

            row.get(
                'event_type',
                'unknown'
            )
        )

        # ====================================
        # MACRO WEIGHT
        # ====================================

        macro_score = macro_weight(

            row.get(
                'stock',
                ''
            )
        )

        # ====================================
        # HYBRID SCORE
        # ====================================

        hybrid_score = (

            (0.6 * similarity_score)

            +

            (0.25 * temp_score)

            +

            (0.15 * sent_score)

        )

        # ====================================
        # FINAL SCORE
        # ====================================

        final_score = (

            hybrid_score

            *

            evt_score

            *

            macro_score
        )

        final_scores.append(
            final_score
        )

    # ========================================
    # SAVE SCORES
    # ========================================

    news_df = news_df.iloc[
        :len(final_scores)
    ]
    
    news_df['final_score'] = final_scores

    # ========================================
    # DAYS OLD
    # ========================================

    current_dt = pd.to_datetime(
        current_date
    )

    news_df['days_old'] = (

        current_dt

        -

        pd.to_datetime(
            news_df['date']
        )

    ).dt.days

    # ========================================
    # SORT
    # ========================================

    news_df = news_df.sort_values(

        by='final_score',

        ascending=False
    )

    # ========================================
    # TOP K
    # ========================================

    top_news = news_df.head(
        top_k
    )

    # ========================================
    # BUILD EVENTS
    # ========================================

    retrieved_events = []

    for _, row in top_news.iterrows():

        retrieved_events.append({

            'headline':
            row.get('headline', ''),

            'date':
            row.get('date', ''),

            'days_old':
            row.get('days_old', 999),

            'news_type':
            row.get('news_type', ''),

            'event_type':
            row.get('event_type', ''),

            'sentiment':
            row.get('sentiment', ''),

            'entities':
            row.get('entities', []),

            'final_score':
            row.get('final_score', 0)
        })

    # ========================================
    # GRAPH NEIGHBORS
    # ========================================

    graph_neighbors = []

    for event in retrieved_events:

        entities = event.get(
            'entities',
            []
        )

        if isinstance(
            entities,
            list
        ):

            graph_neighbors.extend(
                entities
            )

    graph_neighbors = list(
        set(graph_neighbors)
    )

    # ========================================
    # FINAL CONTEXT
    # ========================================

    context = {

        'stock':
        stock,

        'query':
        query,

        'retrieved_events':
        retrieved_events,

        'graph_neighbors':
        graph_neighbors
    }

    return context