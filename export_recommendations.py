from pathlib import Path
import csv
import torch
from torch import nn

DATA_DIR = Path(__file__).resolve().parent
MODEL_FILE = DATA_DIR / "ncf_model.pth"
TRAIN_FILE = DATA_DIR / "train.csv"
MOVIE_MAP_FILE = DATA_DIR / "movie_map.csv"
OUTPUT_FILE = DATA_DIR / "recommendations.csv"
TOP_K = 100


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
            [self.user_mlp(user_ids), self.movie_mlp(movie_ids)], dim=1
        )
        return self.output(
            torch.cat([gmf, self.mlp(mlp_input)], dim=1)
        ).squeeze(1)


checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
num_users = checkpoint["num_users"]
num_movies = checkpoint["num_movies"]

model = NCF(
    num_users,
    num_movies,
    checkpoint["embedding_size"],
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

titles = {}
with MOVIE_MAP_FILE.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        titles[int(row["encoded_movie_id"])] = row["title"]

seen_by_user = [set() for _ in range(num_users)]
with TRAIN_FILE.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        seen_by_user[int(row["user_id"])].add(int(row["movie_id"]))

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["user_id", "rank", "movie_id", "title", "score"])

    with torch.no_grad():
        for user_id in range(num_users):
            candidates = [
                movie_id for movie_id in range(num_movies)
                if movie_id not in seen_by_user[user_id]
            ]
            users = torch.full((len(candidates),), user_id, dtype=torch.long)
            movies = torch.tensor(candidates, dtype=torch.long)
            scores = model(users, movies)

            count = min(TOP_K, len(candidates))
            values, positions = torch.topk(scores, k=count)

            for rank, (score, position) in enumerate(
                zip(values.tolist(), positions.tolist()), start=1
            ):
                movie_id = candidates[position]
                writer.writerow([
                    user_id,
                    rank,
                    movie_id,
                    titles.get(movie_id, "Unknown"),
                    score,
                ])

print(f"Exported: {OUTPUT_FILE}")