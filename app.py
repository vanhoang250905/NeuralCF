from pathlib import Path
import csv
import sqlite3
from flask import Flask, redirect, render_template_string, request, url_for
from flask import Flask, flash, redirect, render_template_string, request, url_for
import subprocess
import sys
import os
import torch
from torch import nn
import threading
from flask import Flask, flash, jsonify, redirect, render_template_string, request, url_for

DATA_DIR = Path(r"D:\DOANHOCSAU")
TRAIN_FILE = DATA_DIR / "train.csv"
MOVIE_MAP_FILE = DATA_DIR / "movie_map.csv"
DB_FILE = DATA_DIR / "feedback.db"

TOP_K = 10
SHRINKAGE = 10.0

app = Flask(__name__)
app.secret_key = "cinematch-demo-local"

def load_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


train_rows = load_csv(TRAIN_FILE)
movie_rows = load_csv(MOVIE_MAP_FILE)

NUM_USERS = max(int(row["user_id"]) for row in train_rows) + 1
NUM_MOVIES = max(int(row["encoded_movie_id"]) for row in movie_rows) + 1

movie_titles = {
    int(row["encoded_movie_id"]): row["title"]
    for row in movie_rows
}

# Hồ sơ tương tác train cho từng user
# Những phim user đã tương tác trong tập train
seen_by_user = [set() for _ in range(NUM_USERS)]
for row in train_rows:
    seen_by_user[int(row["user_id"])].add(int(row["movie_id"]))

# Nạp danh sách NCF đã xuất từ Colab
MODEL_FILE = DATA_DIR / "ncf_model.pth"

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
        gmf_vector = self.user_gmf(user_ids) * self.movie_gmf(movie_ids)

        mlp_input = torch.cat(
            [self.user_mlp(user_ids), self.movie_mlp(movie_ids)],
            dim=1,
        )
        mlp_vector = self.mlp(mlp_input)

        combined = torch.cat([gmf_vector, mlp_vector], dim=1)
        return self.output(combined).squeeze(1)
        
def load_ncf_model():
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=True,
    )
    loaded_model = NCF(
        checkpoint["num_users"],
        checkpoint["num_movies"],
        checkpoint["embedding_size"],
    )
    loaded_model.load_state_dict(checkpoint["state_dict"])
    loaded_model.eval()
    return loaded_model

model = load_ncf_model()

def get_recommendations(user_id):
    with sqlite3.connect(DB_FILE) as connection:
        rows = connection.execute(
            "SELECT movie_id FROM feedback WHERE user_id = ?",
            (user_id,),
        ).fetchall()

    rated_movies = {int(row[0]) for row in rows}
    excluded = seen_by_user[user_id] | rated_movies
    candidates = [
        movie_id for movie_id in range(NUM_MOVIES)
        if movie_id not in excluded
    ]

    ranked = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(candidates), 4096):
            batch = candidates[start:start + 4096]
            users = torch.full((len(batch),), user_id, dtype=torch.long)
            movies = torch.tensor(batch, dtype=torch.long)

            scores = torch.sigmoid(model(users, movies)).tolist()

            ranked.extend(
                {
                    "movie_id": movie_id,
                    "title": movie_titles.get(movie_id, "Unknown"),
                    "score": score,
                }
                for movie_id, score in zip(batch, scores)
            )

    ranked.sort(key=lambda movie: movie["score"], reverse=True)
    return ranked[:TOP_K]

def init_database():
    with sqlite3.connect(DB_FILE) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                label INTEGER NOT NULL,
                rating INTEGER,
                created_at TEXT,
                PRIMARY KEY (user_id, movie_id)
            )
        """)

        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(feedback)")
        }

        # Bổ sung cột cho database đã được tạo từ phiên bản trước
        if "rating" not in columns:
            connection.execute("ALTER TABLE feedback ADD COLUMN rating INTEGER")

        if "created_at" not in columns:
            connection.execute("ALTER TABLE feedback ADD COLUMN created_at TEXT")





    def forward(self, user_ids, movie_ids):
        gmf_vector = self.user_gmf(user_ids) * self.movie_gmf(movie_ids)

        mlp_input = torch.cat(
            [self.user_mlp(user_ids), self.movie_mlp(movie_ids)],
            dim=1,
        )
        mlp_vector = self.mlp(mlp_input)

        combined = torch.cat([gmf_vector, mlp_vector], dim=1)
        return self.output(combined).squeeze(1)

def retrain_ncf_and_reload():
    global model

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [sys.executable, str(DATA_DIR / "retrain_ncf.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout)[-1000:])
    model = load_ncf_model()
    return feedback_rows_for_app()

retrain_lock = threading.Lock()
retrain_pending = False
retrain_status_data = {
    "state": "idle",
    "message": "Chưa có tác vụ huấn luyện.",
}  

PAGE = """
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CineMatch — Gợi ý phim</title>
  <style>
    * { box-sizing: border-box; }

    :root {
      --bg: #090b10;
      --panel: #11151e;
      --panel-light: #171c27;
      --text: #f5f6fa;
      --muted: #9299aa;
      --accent: #b7f36b;
      --line: rgba(255,255,255,.09);
    }

    body {
      margin: 0;
      color: var(--text);
      background:
        radial-gradient(ellipse at 15% 0%, #26301d 0, transparent 35%),
        radial-gradient(ellipse at 90% 12%, #25203c 0, transparent 32%),
        var(--bg);
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      min-height: 100vh;
    }

    .container { width: min(1160px, calc(100% - 40px)); margin: auto; }

    header {
      height: 76px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--line);
    }

    .brand { display: flex; align-items: center; gap: 11px; font-weight: 800; }
    .brand-icon {
      width: 38px; height: 38px; display: grid; place-items: center;
      border-radius: 12px; background: var(--accent); color: #111;
      font-size: 20px;
    }
    .brand-name { font-size: 18px; letter-spacing: -.4px; }
    .brand-name span { color: var(--accent); }

    .header-note { color: var(--muted); font-size: 13px; }

    .hero {
      display: grid;
      grid-template-columns: 1.4fr .8fr;
      align-items: center;
      gap: 24px;
      padding: 52px 0 38px;
    }

    .eyebrow {
      color: var(--accent); text-transform: uppercase; letter-spacing: 2px;
      font-size: 11px; font-weight: 800;
    }

    h1 {
      margin: 12px 0;
      max-width: 650px;
      font-size: clamp(34px, 5vw, 58px);
      line-height: 1.04;
      letter-spacing: -2.5px;
    }

    h1 span { color: var(--accent); }
    .intro { max-width: 570px; color: var(--muted); line-height: 1.7; }

    .user-panel {
      padding: 21px;
      background: linear-gradient(145deg, #171c27, #10131b);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 16px 50px #0005;
    }

    .user-panel label {
      display: block; color: var(--muted); font-size: 12px;
      margin-bottom: 10px;
    }

    .user-controls { display: flex; gap: 9px; }

    select, button {
      font: inherit; border: 0; border-radius: 10px;
    }

    select {
      flex: 1; min-width: 0; padding: 12px;
      color: var(--text); background: #222836;
    }

    button { cursor: pointer; transition: .18s ease; }
    button:hover { transform: translateY(-1px); filter: brightness(1.08); }

    .primary {
      padding: 12px 16px; color: #111; font-weight: 800;
      background: var(--accent);
    }

    .stats {
      display: flex; gap: 10px; flex-wrap: wrap; margin-top: 18px;
    }

    .stat {
      padding: 8px 11px; border-radius: 999px;
      color: #c4c9d4; background: #ffffff0b; font-size: 11px;
      border: 1px solid var(--line);
    }

    .section-heading {
      display: flex; justify-content: space-between; align-items: end;
      gap: 16px; margin: 18px 0;
    }

    h2 { margin: 0; font-size: 24px; letter-spacing: -.6px; }
    .section-sub { color: var(--muted); margin-top: 7px; font-size: 13px; }
    .count { color: var(--accent); font-size: 13px; font-weight: 700; }

    .grid {
      display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 16px; padding-bottom: 42px;
    }

    .movie-card {
      overflow: hidden; border: 1px solid var(--line); border-radius: 15px;
      background: var(--panel); transition: .2s ease;
    }

    .movie-card:hover {
      transform: translateY(-5px); border-color: #b7f36b66;
      box-shadow: 0 18px 38px #0006;
    }

    .poster {
      height: 178px; position: relative; display: flex;
      align-items: end; padding: 15px; overflow: hidden;
      background:
        radial-gradient(circle at 75% 25%, #ffffff45, transparent 20%),
        linear-gradient(145deg, #564c83, #211d38 70%);
    }
    .poster::before {
      content: ""; position: absolute; width: 145px; height: 145px;
      right: -32px; top: -38px; border: 1px solid #ffffff30;
      border-radius: 50%; box-shadow: 0 0 0 18px #ffffff08, 0 0 0 38px #ffffff06;
    }
    .poster-1 { background: linear-gradient(145deg, #76523d, #291d26 75%); }
    .poster-2 { background: linear-gradient(145deg, #375b69, #172632 75%); }
    .poster-3 { background: linear-gradient(145deg, #655d31, #242319 75%); }
    .poster-4 { background: linear-gradient(145deg, #723e50, #291824 75%); }
    .poster-5 { background: linear-gradient(145deg, #345b45, #17271f 75%); }

    .rank {
      position: absolute; top: 12px; left: 12px;
      padding: 6px 9px; border-radius: 8px;
      color: #10130d; background: var(--accent);
      font-size: 11px; font-weight: 900;
    }

    .poster-symbol {
      position: relative; z-index: 1; font-size: 39px;
      filter: drop-shadow(0 4px 10px #0008);
    }

    .movie-info { padding: 13px; }
    .movie-title {
      min-height: 42px; font-size: 14px; line-height: 1.45;
      font-weight: 700;
    }
    .score {
      color: var(--muted); font-size: 11px; margin-top: 7px;
    }

    .actions { display: flex; gap: 7px; margin-top: 13px; }
    .actions form { flex: 1; }
    .actions button {
      width: 100%; padding: 9px 5px; color: #dfe3ec;
      background: #ffffff0b; border: 1px solid var(--line);
      font-size: 11px;
    }
    .actions .like:hover { color: var(--accent); }
    .actions .dislike:hover { color: #ff8989; }

    .empty {
      padding: 38px; text-align: center; color: var(--muted);
      border: 1px dashed var(--line); border-radius: 15px;
    }

    footer {
      padding: 20px 0 30px; border-top: 1px solid var(--line);
      color: var(--muted); font-size: 12px;
    }

    @media (max-width: 950px) {
      .grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    @media (max-width: 650px) {
      .container { width: min(100% - 26px, 520px); }
      .header-note { display: none; }
      .hero { grid-template-columns: 1fr; padding-top: 34px; }
      .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; }
      .poster { height: 150px; }
      h1 { letter-spacing: -1.5px; }
    }
    @media (max-width: 370px) {
      .grid { grid-template-columns: 1fr; }
    }
    .notice {
    margin-top: 18px;
    padding: 13px 16px;
    border: 1px solid #b7f36b55;
    border-radius: 10px;
    color: #dff7c2;
    background: #b7f36b12;
    }
    .notice.error {
    border-color: #ff898955;
    color: #ffc4c4;
    background: #ff898912;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="brand-icon">▶</div>
        <div class="brand-name">Cine<span>Match</span></div>
      </div>
      <div class="header-note">Khám phá bộ phim tiếp theo của bạn</div>
      
    </header> 
    {% with messages = get_flashed_messages(with_categories=true) %}
  {% for category, message in messages %}
    <div class="notice {{ category }}">{{ message }}</div>
  {% endfor %}
  {% endwith %}
  <div id="training-status" class="notice" hidden></div>

    <section class="hero">
      <div>
        <div class="eyebrow">MovieLens · Hệ thống gợi ý phim</div>
        <h1>Phim hay dành riêng <span>cho bạn.</span></h1>
        <p class="intro">
          Khám phá những bộ phim được đề xuất từ lịch sử đánh giá.
          Đánh dấu thích hoặc không thích để cập nhật danh sách lần sau.
        </p>
        <div class="stats">
          <span class="stat">🎞 1.682 phim</span>
          <span class="stat">👥 943 hồ sơ</span>
          <span class="stat">✨ Neural CF · GMF + MLP</span>
        </div>
      </div>

      <form class="user-panel" method="get" action="/">
        <label for="user_id">ĐANG XEM GỢI Ý CHO</label>
        <div class="user-controls">
          <select id="user_id" name="user_id">
            {% for uid in user_ids %}
              <option value="{{ uid }}" {% if uid == user_id %}selected{% endif %}>
                Hồ sơ người dùng {{ uid }}
              </option>
            {% endfor %}
          </select>
          <button class="primary" type="submit">Xem phim</button>
        </div>
      </form>
    </section>

    <section>
      <div class="section-heading">
        <div>
          <h2>Đề xuất cho bạn</h2>
          <div class="section-sub">Xếp hạng bằng Neural Collaborative Filtering</div>
        </div>
        <div class="count">TOP {{ recommendations|length }}</div>
      </div>

      {% if recommendations %}
        <div class="grid">
          {% for movie in recommendations %}
            <article class="movie-card">
              <div class="poster poster-{{ loop.index0 % 6 }}">
                <span class="rank">#{{ loop.index }}</span>
                <span class="poster-symbol">🎬</span>
              </div>
              <div class="movie-info">
                <div class="movie-title">{{ movie.title }}</div>
                <div class="score">
                  Điểm phù hợp: {{ "%.3f"|format(movie.score) }}
                </div>
                <div class="actions">
                  <form method="post" action="/feedback">
                    <input type="hidden" name="user_id" value="{{ user_id }}">
                    <input type="hidden" name="movie_id" value="{{ movie.movie_id }}">

                    <select name="rating" required>
                      <option value="">Chấm sao</option>
                      <option value="1">★☆☆☆☆ — 1 sao</option>
                      <option value="2">★★☆☆☆ — 2 sao</option>
                      <option value="3">★★★☆☆ — 3 sao</option>
                      <option value="4">★★★★☆ — 4 sao</option>
                      <option value="5">★★★★★ — 5 sao</option>
                    </select>

                    <button class="primary" type="submit">Lưu đánh giá</button>
                  </form>
                </div>
              </div>
            </article>
          {% endfor %}
        </div>
      {% else %}
        <div class="empty">Chưa có phim phù hợp để gợi ý cho hồ sơ này.</div>
      {% endif %}
    </section>

    <footer>
      CineMatch · Đồ án hệ thống gợi ý phim · Phản hồi được lưu trên máy này.
    </footer>
  </div>
  <script>
async function updateTrainingStatus() {
  const box = document.getElementById("training-status");

  try {
    const response = await fetch("/training-status");
    const data = await response.json();

    if (data.state === "running" ||
        data.state === "success" ||
        data.state === "error") {
      box.textContent = data.message;
      box.hidden = false;
      box.classList.toggle("error", data.state === "error");
    } else {
      box.hidden = true;
    }
  } catch (error) {
    console.error("Không lấy được trạng thái huấn luyện:", error);
  }
}

updateTrainingStatus();
setInterval(updateTrainingStatus, 2000);
</script>  

</body>
</html>
"""
@app.route("/", methods=["GET"])
def home():
    try:
        user_id = int(request.args.get("user_id", "10"))
    except ValueError:
        user_id = 10

    user_id = max(0, min(user_id, NUM_USERS - 1))

    return render_template_string(
        PAGE,
        user_id=user_id,
        user_ids=range(NUM_USERS),
        recommendations=get_recommendations(user_id),
    )

@app.route("/feedback", methods=["POST"])
def save_feedback():
    try:
        user_id = int(request.form["user_id"])
        movie_id = int(request.form["movie_id"])
        rating = int(request.form["rating"])
    except (KeyError, ValueError):
        return "Đánh giá không hợp lệ", 400

    if not (0 <= user_id < NUM_USERS):
        return "User ID không hợp lệ", 400
    if not (0 <= movie_id < NUM_MOVIES):
        return "Movie ID không hợp lệ", 400
    if not (1 <= rating <= 5):
        return "Điểm đánh giá phải từ 1 đến 5", 400

    label = 1 if rating >= 4 else 0

    # Lưu phản hồi trước; khi thoát khỏi with, SQLite tự commit.
    with sqlite3.connect(DB_FILE) as connection:
        connection.execute(
            """
            INSERT INTO feedback
                (user_id, movie_id, label, rating, created_at)
            VALUES
                (?, ?, ?, ?, datetime('now', 'localtime'))
            ON CONFLICT(user_id, movie_id)
            DO UPDATE SET
                label = excluded.label,
                rating = excluded.rating,
                created_at = excluded.created_at
            """,
            (user_id, movie_id, label, rating),
        )
        # Lên lịch huấn luyện nền sau khi phản hồi đã được lưu.
    started = schedule_retrain()

    if started:
        flash(
            f"Đã lưu đánh giá {rating} sao. NCF đang huấn luyện nền.",
            "success",
        )
    else:
        flash(
            f"Đã lưu đánh giá {rating} sao. NCF đang huấn luyện; "
            "phản hồi này sẽ được đưa vào lượt cập nhật tiếp theo.",
            "success",
        )

    return redirect(url_for("home", user_id=user_id))
    


def feedback_rows_for_app():
    with sqlite3.connect(DB_FILE) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM feedback"
        ).fetchone()
    return row[0]

def retrain_worker():
    global retrain_pending

    while True:
        with retrain_lock:
            retrain_pending = False
            retrain_status_data.update(
                state="running",
                message="NCF đang huấn luyện nền...",
            )

        try:
            count = retrain_ncf_and_reload()
            result = {
                "state": "success",
                "message": f"NCF đã cập nhật từ {count} phản hồi.",
            }
        except Exception as exc:
            app.logger.exception("Huấn luyện NCF nền thất bại")
            result = {
                "state": "error",
                "message": f"Huấn luyện NCF thất bại: {exc}",
            }

        with retrain_lock:
            if retrain_pending:
                # Có đánh giá mới trong lúc huấn luyện; chạy thêm một lượt
                continue

            retrain_status_data.update(result)
            return


def schedule_retrain():
    global retrain_pending

    with retrain_lock:
        if retrain_status_data["state"] == "running":
            retrain_pending = True
            return False

        retrain_status_data.update(
            state="running",
            message="NCF đang huấn luyện nền...",
        )

        threading.Thread(target=retrain_worker, daemon=True).start()
        return True


@app.route("/training-status")
def training_status():
    with retrain_lock:
        return jsonify(retrain_status_data.copy())

if __name__ == "__main__":
    init_database()
    print("Mở trình duyệt tại http://127.0.0.1:5000")
    app.run(debug=False)

