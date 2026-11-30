from pathlib import Path
import csv
import random
import sqlite3

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).resolve().parent

TRAIN_FILE = DATA_DIR / "train.csv"
FEEDBACK_DB = DATA_DIR / "feedback.db"
MODEL_FILE = DATA_DIR / "ncf_model.pth"

NUM_USERS = 943
NUM_MOVIES = 1682
EMBEDDING_SIZE = 16
EPOCHS = 10
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
NEGATIVES_PER_POSITIVE = 4

random.seed(42)
torch.manual_seed(42)


class NCF(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size):
        super().__init__()
        self.user_gmf = nn.Embedding(num_users, embedding_size)
        self.movie_gmf = nn.Embedding(num_movies, embedding_size)
        self.user_mlp = nn.Embedding(num_users, embedding_size)
        self.movie_mlp = nn.Embedding(num_movies, embedding_size)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.output = nn.Linear(embedding_size + 32, 1)

    def forward(self, user_ids, movie_ids):
        gmf = self.user_gmf(user_ids) * self.movie_gmf(movie_ids)
        mlp_input = torch.cat(
            [self.user_mlp(user_ids), self.movie_mlp(movie_ids)],
            dim=1,
        )
        mlp = self.mlp(mlp_input)
        return self.output(torch.cat([gmf, mlp], dim=1)).squeeze(1)


# Nạp tương tác train gốc
interactions = {}
with TRAIN_FILE.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = (int(row["user_id"]), int(row["movie_id"]))
        interactions[key] = int(row["label"])

# Phản hồi mới nhất của mỗi cặp user-phim ghi đè nhãn cũ nếu có
feedback_rows = []
if FEEDBACK_DB.exists():
    with sqlite3.connect(FEEDBACK_DB) as connection:
        feedback_rows = connection.execute(
            "SELECT user_id, movie_id, label FROM feedback"
        ).fetchall()

for user_id, movie_id, label in feedback_rows:
    interactions[(int(user_id), int(movie_id))] = int(label)

users, movies, labels = [], [], []
seen_by_user = [set() for _ in range(NUM_USERS)]

for (user_id, movie_id), label in interactions.items():
    users.append(user_id)
    movies.append(movie_id)
    labels.append(float(label))
    seen_by_user[user_id].add(movie_id)

# Thêm mẫu âm từ phim chưa xuất hiện trong lịch sử train
fit_users = users.copy()
fit_movies = movies.copy()
fit_labels = labels.copy()

negative_candidates = [
    [
        movie_id for movie_id in range(NUM_MOVIES)
        if movie_id not in seen_by_user[user_id]
    ]
    for user_id in range(NUM_USERS)
]

for user_id, label in zip(users, labels):
    if label != 1:
        continue

    choices = negative_candidates[user_id]
    for _ in range(NEGATIVES_PER_POSITIVE):
        if choices:
            fit_users.append(user_id)
            fit_movies.append(random.choice(choices))
            fit_labels.append(0.0)

dataset = TensorDataset(
    torch.tensor(fit_users, dtype=torch.long),
    torch.tensor(fit_movies, dtype=torch.long),
    torch.tensor(fit_labels, dtype=torch.float32),
)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = NCF(NUM_USERS, NUM_MOVIES, EMBEDDING_SIZE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.BCEWithLogitsLoss()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for batch_users, batch_movies, batch_labels in loader:
        optimizer.zero_grad()
        logits = model(batch_users, batch_movies)
        loss = loss_fn(logits, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_labels)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {total_loss / len(dataset):.4f}"
    )

temporary_file = DATA_DIR / "ncf_model_temp.pth"
torch.save(
    {
        "state_dict": model.state_dict(),
        "num_users": NUM_USERS,
        "num_movies": NUM_MOVIES,
        "embedding_size": EMBEDDING_SIZE,
    },
    temporary_file,
)
temporary_file.replace(MODEL_FILE)

print(f"NCF updated from {len(feedback_rows)} feedback entries.")
print(f"Model saved: {MODEL_FILE}")