import os
import math
import pickle
import pandas as pd
import networkx as nx

from datetime import datetime

# ============================================
# CONFIG
# ============================================

INPUT_PATH = (
    "data/processed/graph/"
    "news_events.csv"
)

OUTPUT_DIR = (
    "data/processed/graph"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

GRAPH_PATH = os.path.join(

    OUTPUT_DIR,

    "financial_graph.gpickle"
)

# ============================================
# TEMPORAL CONFIG
# ============================================

LAMBDA_DECAY = 0.01

TODAY = pd.Timestamp.now()

# ============================================
# LOAD DATA
# ============================================

print("\n================================")
print("LOADING NEWS EVENTS")
print("================================")

df = pd.read_csv(
    INPUT_PATH
)

print(f"Rows: {len(df)}")

# ============================================
# DATE PARSING
# ============================================

df['date'] = pd.to_datetime(

    df['date'],

    errors='coerce'
)

df.dropna(

    subset=['date'],

    inplace=True
)

# ============================================
# SORT BY DATE
# ============================================

df.sort_values(

    by='date',

    inplace=True
)

df.reset_index(

    drop=True,

    inplace=True
)

# ============================================
# CREATE GRAPH
# ============================================

print("\n================================")
print("BUILDING TEMPORAL GRAPH")
print("================================")

G = nx.Graph()

# ============================================
# SECTOR MAPPING
# ============================================

SECTOR_MAPPING = {

    "BBCA": "BANKING",
    "BBRI": "BANKING",
    "BMRI": "BANKING",
    "BBNI": "BANKING",

    "ANTM": "MINING",
    "INCO": "MINING",
    "MDKA": "MINING",
    "ADRO": "MINING",

    "TLKM": "TELCO",
    "EXCL": "TELCO",

    "GOTO": "TECH",
    "BUKA": "TECH",

    "ICBP": "CONSUMER",
    "INDF": "CONSUMER",
    "UNVR": "CONSUMER",

    "PGAS": "ENERGY",
    "MEDC": "ENERGY"
}

# ============================================
# MACRO IMPACT MAPPING
# ============================================

MACRO_TO_SECTOR = {

    "BANK_INDONESIA": [
        "BANKING"
    ],

    "FED": [
        "BANKING",
        "TECH"
    ],

    "INFLATION": [
        "CONSUMER",
        "BANKING"
    ],

    "USD_IDR": [
        "MINING",
        "ENERGY"
    ],

    "OIL": [
        "ENERGY"
    ],

    "NICKEL": [
        "MINING"
    ],

    "COAL": [
        "ENERGY"
    ],

    "CPO": [
        "CONSUMER"
    ],

    "GOLD": [
        "MINING"
    ],

    "CHINA": [
        "MINING"
    ],

    "RECESSION": [
        "BANKING",
        "TECH",
        "CONSUMER"
    ],

    "WAR": [
        "ENERGY",
        "MINING"
    ]
}

# ============================================
# CREATE SECTOR NODES
# ============================================

all_sectors = set(
    SECTOR_MAPPING.values()
)

for sector in all_sectors:

    G.add_node(

        sector,

        node_type="sector"
    )

# ============================================
# TEMPORAL EVENT STORAGE
# ============================================

entity_event_history = {}

# ============================================
# LOOP ROWS
# ============================================

for idx, row in df.iterrows():

    try:

        # ====================================
        # BASIC INFO
        # ====================================

        headline = str(
            row['headline']
        )

        stock = str(
            row['stock']
        )

        news_type = str(
            row['news_type']
        )

        event_type = str(
            row['event_type']
        )

        sentiment = str(
            row['event_sentiment']
        )

        date = row['date']

        entity_str = str(
            row['entities']
        )

        # ====================================
        # TEMPORAL INFO
        # ====================================

        days_old = (

            TODAY - date
        ).days

        recency_score = math.exp(

            -LAMBDA_DECAY * days_old
        )

        # ====================================
        # EVENT NODE
        # ====================================

        event_node = (
            f"EVENT_{idx}"
        )

        # ====================================
        # ADD EVENT NODE
        # ====================================

        G.add_node(

            event_node,

            node_type="event",

            headline=headline,

            event_type=event_type,

            sentiment=sentiment,

            news_type=news_type,

            timestamp=str(date),

            days_old=days_old,

            recency_score=recency_score
        )

        # ====================================
        # STOCK NODE
        # ====================================

        if stock != "MACRO":

            G.add_node(

                stock,

                node_type="stock"
            )

            # ================================
            # EVENT -> STOCK
            # ================================

            G.add_edge(

                event_node,

                stock,

                relation="affects",

                weight=recency_score
            )

            # ================================
            # STOCK -> SECTOR
            # ================================

            if stock in SECTOR_MAPPING:

                sector = SECTOR_MAPPING[
                    stock
                ]

                G.add_edge(

                    stock,

                    sector,

                    relation="belongs_to"
                )

        # ====================================
        # ENTITY PROCESSING
        # ====================================

        entity_list = [

            x.strip()

            for x in entity_str.split(",")
        ]

        # ====================================
        # LOOP ENTITIES
        # ====================================

        for entity in entity_list:

            if entity == "":

                continue

            # ================================
            # ADD ENTITY NODE
            # ================================

            G.add_node(

                entity,

                node_type="entity"
            )

            # ================================
            # EVENT -> ENTITY
            # ================================

            G.add_edge(

                event_node,

                entity,

                relation="mentions",

                weight=recency_score
            )

            # ================================
            # MACRO -> SECTOR
            # ================================

            if entity in MACRO_TO_SECTOR:

                impacted_sectors = (

                    MACRO_TO_SECTOR[
                        entity
                    ]
                )

                for sector in impacted_sectors:

                    G.add_edge(

                        entity,

                        sector,

                        relation="impacts"
                    )

            # ================================
            # TEMPORAL EVENT HISTORY
            # ================================

            if entity not in entity_event_history:

                entity_event_history[
                    entity
                ] = []

            entity_event_history[
                entity
            ].append(

                (
                    event_node,
                    date
                )
            )

    except Exception as e:

        print(f"Row error: {e}")

# ============================================
# CREATE TEMPORAL EDGES
# ============================================

print("\n================================")
print("CREATING TEMPORAL EDGES")
print("================================")

temporal_edge_count = 0

for entity, events in entity_event_history.items():

    # ========================================
    # SORT EVENTS BY TIME
    # ========================================

    events = sorted(

        events,

        key=lambda x: x[1]
    )

    # ========================================
    # CREATE CHRONOLOGICAL EDGES
    # ========================================

    for i in range(

        len(events) - 1
    ):

        current_event = events[i][0]

        next_event = events[i + 1][0]

        current_date = events[i][1]

        next_date = events[i + 1][1]

        # ====================================
        # TIME GAP
        # ====================================

        gap_days = (

            next_date - current_date
        ).days

        # ====================================
        # TEMPORAL EDGE WEIGHT
        # ====================================

        temporal_weight = math.exp(

            -0.05 * gap_days
        )

        # ====================================
        # ADD TEMPORAL EDGE
        # ====================================

        G.add_edge(

            current_event,

            next_event,

            relation="temporal",

            weight=temporal_weight,

            time_gap=gap_days
        )

        temporal_edge_count += 1

# ============================================
# SUMMARY
# ============================================

print("\n================================")
print("GRAPH SUMMARY")
print("================================")

print(f"Nodes           : {G.number_of_nodes()}")

print(f"Edges           : {G.number_of_edges()}")

print(f"Temporal Edges  : {temporal_edge_count}")

# ============================================
# NODE TYPE DISTRIBUTION
# ============================================

node_types = []

for node, attrs in G.nodes(data=True):

    node_type = attrs.get(
        'node_type',
        'unknown'
    )

    node_types.append(node_type)

node_type_counts = pd.Series(
    node_types
).value_counts()

print("\n================================")
print("NODE TYPE DISTRIBUTION")
print("================================")

print(node_type_counts)

# ============================================
# SAVE GRAPH
# ============================================

with open(
    GRAPH_PATH,
    "wb"
) as f:

    pickle.dump(G, f)

print("\n================================")
print("TEMPORAL GRAPH SAVED")
print("================================")

print(GRAPH_PATH)

# ============================================
# SAMPLE TEMPORAL NODES
# ============================================

print("\n================================")
print("SAMPLE EVENT NODES")
print("================================")

sample_events = [

    (n, d)

    for n, d in G.nodes(data=True)

    if d.get('node_type') == 'event'
][:5]

for node in sample_events:

    print(node)

# ============================================
# SAMPLE TEMPORAL EDGES
# ============================================

print("\n================================")
print("SAMPLE TEMPORAL EDGES")
print("================================")

temporal_edges = [

    (u, v, d)

    for u, v, d in G.edges(data=True)

    if d.get('relation') == 'temporal'
][:10]

for edge in temporal_edges:

    print(edge)