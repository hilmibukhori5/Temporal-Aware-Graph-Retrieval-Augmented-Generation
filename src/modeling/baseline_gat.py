import os
import glob
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn.functional as F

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

from torch_geometric.utils import (
    from_networkx
)

from torch_geometric.nn import (
    GATConv
)

# ============================================
# CONFIG
# ============================================

LABEL_PATH = (
    "data/processed/labels/"
    "ground_truth_labels.csv"
)

GRAPH_PATH = (
    "data/processed/graph/"
    "financial_graph.graphml"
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

labels_df = labels_df.dropna()

print(f"Labels rows: {len(labels_df)}")

# ============================================
# LOAD GRAPH
# ============================================

print("\n================================")
print("LOADING GRAPH")
print("================================")

G = nx.read_graphml(
    GRAPH_PATH
)

print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

# ============================================
# BUILD NODE FEATURES
# ============================================

print("\n================================")
print("BUILDING NODE FEATURES")
print("================================")

stock_files = glob.glob(
    os.path.join(
        STOCK_DIR,
        "*.csv"
    )
)

feature_rows = []
targets = []
node_names = []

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

    df = pd.read_csv(file_path)

    # ========================================
    # DATE COLUMN
    # ========================================

    if 'date' in df.columns:

        date_col = 'date'

    elif 'Date' in df.columns:

        date_col = 'Date'

    else:

        continue

    # ========================================
    # CLOSE COLUMN
    # ========================================

    if 'close' in df.columns:

        close_col = 'close'

    elif 'Close' in df.columns:

        close_col = 'Close'

    else:

        continue

    # ========================================
    # VOLUME COLUMN
    # ========================================

    if 'volume' in df.columns:

        volume_col = 'volume'

    elif 'Volume' in df.columns:

        volume_col = 'Volume'

    else:

        continue

    # ========================================
    # PARSE DATE
    # ========================================

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors='coerce'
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

    df = df.dropna()

    # ========================================
    # LABELS
    # ========================================

    stock_labels = labels_df[
        labels_df['stock'] == stock_name
    ]

    print(
        f"Matched labels: {len(stock_labels)}"
    )

    # ========================================
    # LOOP LABELS
    # ========================================

    for idx, label_row in stock_labels.iterrows():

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
        # FEATURE VECTOR
        # ====================================

        feature_vector = [

            nearest_row[
                'daily_return'
            ],

            nearest_row[
                'volume_feature'
            ],

            nearest_row[
                'volatility_7d'
            ],

            nearest_row[
                'momentum_7d'
            ],

            nearest_row[
                'rolling_mean_7'
            ],

            nearest_row[
                'rolling_std_14'
            ]
        ]

        feature_rows.append(
            feature_vector
        )

        targets.append(
            target
        )

        node_names.append(
            f"{stock_name}_{idx}"
        )

# ============================================
# FEATURE MATRIX
# ============================================

X = np.array(
    feature_rows
)

y = np.array(
    targets
)

print("\n================================")
print("FINAL FEATURE MATRIX")
print("================================")

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

if len(X) == 0:

    raise ValueError(
        "Feature matrix empty."
    )

# ============================================
# SCALE FEATURES
# ============================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# ============================================
# BUILD GRAPH
# ============================================

print("\n================================")
print("BUILDING PYG GRAPH")
print("================================")

graph = nx.Graph()

# ============================================
# ADD NODES
# ============================================

for i in range(len(node_names)):

    graph.add_node(

        i,

        x=X[i],

        y=int(y[i])
    )

# ============================================
# TEMPORAL EDGES
# ============================================

for i in range(len(node_names) - 1):

    graph.add_edge(
        i,
        i + 1
    )

    if i + 2 < len(node_names):

        graph.add_edge(
            i,
            i + 2
        )

# ============================================
# CONVERT TO PYG
# ============================================

pyg_graph = from_networkx(
    graph
)

pyg_graph.x = torch.tensor(
    X,
    dtype=torch.float
)

pyg_graph.y = torch.tensor(
    y,
    dtype=torch.long
)

# ============================================
# TRAIN TEST MASK
# ============================================

num_nodes = len(X)

indices = np.arange(
    num_nodes
)

train_idx, test_idx = train_test_split(

    indices,

    test_size=0.2,

    random_state=42,

    stratify=y
)

train_mask = torch.zeros(
    num_nodes,
    dtype=torch.bool
)

test_mask = torch.zeros(
    num_nodes,
    dtype=torch.bool
)

train_mask[train_idx] = True
test_mask[test_idx] = True

pyg_graph.train_mask = train_mask
pyg_graph.test_mask = test_mask

# ============================================
# GAT MODEL
# ============================================

class GAT(torch.nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        heads=4
    ):

        super().__init__()

        self.gat1 = GATConv(

            input_dim,

            hidden_dim,

            heads=heads,

            dropout=0.2
        )

        self.gat2 = GATConv(

            hidden_dim * heads,

            output_dim,

            heads=1,

            concat=False,

            dropout=0.2
        )

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.gat1(
            x,
            edge_index
        )

        x = F.elu(x)

        x = F.dropout(
            x,
            p=0.2,
            training=self.training
        )

        x = self.gat2(
            x,
            edge_index
        )

        return x

# ============================================
# DEVICE
# ============================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

print(f"\nUsing device: {device}")

# ============================================
# MODEL
# ============================================

model = GAT(

    input_dim=pyg_graph.num_node_features,

    hidden_dim=32,

    output_dim=2
).to(device)

pyg_graph = pyg_graph.to(device)

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.005,

    weight_decay=5e-4
)

criterion = torch.nn.CrossEntropyLoss()

# ============================================
# TRAINING
# ============================================

print("\n================================")
print("TRAINING GAT")
print("================================")

model.train()

for epoch in range(1, 301):

    optimizer.zero_grad()

    out = model(

        pyg_graph.x,

        pyg_graph.edge_index
    )

    loss = criterion(

        out[pyg_graph.train_mask],

        pyg_graph.y[
            pyg_graph.train_mask
        ]
    )

    loss.backward()

    optimizer.step()

    if epoch % 20 == 0:

        print(
            f"Epoch {epoch} | "
            f"Loss: {loss.item():.4f}"
        )

# ============================================
# EVALUATION
# ============================================

print("\n================================")
print("EVALUATION")
print("================================")

model.eval()

with torch.no_grad():

    logits = model(

        pyg_graph.x,

        pyg_graph.edge_index
    )

    preds = logits.argmax(
        dim=1
    )

# ============================================
# TEST RESULTS
# ============================================

y_true = pyg_graph.y[
    pyg_graph.test_mask
].cpu().numpy()

y_pred = preds[
    pyg_graph.test_mask
].cpu().numpy()

# ============================================
# METRICS
# ============================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred
)

recall = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

# ============================================
# RESULTS
# ============================================

print("\n================================")
print("GAT")
print("================================")

print(f"Accuracy          : {accuracy:.4f}")

print(f"Balanced Accuracy : {balanced_acc:.4f}")

print(f"Precision         : {precision:.4f}")

print(f"Recall            : {recall:.4f}")

print(f"F1 Score          : {f1:.4f}")

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_true,
        y_pred
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred
    )
)

# ============================================
# SAVE PREDICTIONS
# ============================================

os.makedirs(
    "outputs/baselines",
    exist_ok=True
)

results_df = pd.DataFrame({

    'actual':
    y_true,

    'predicted':
    y_pred
})

results_df.to_csv(

    "outputs/baselines/"
    "gat_predictions.csv",

    index=False
)

print("\nSaved predictions:")
print(
    "outputs/baselines/"
    "gat_predictions.csv"
)