from pathlib import Path
import csv
import sqlite3
import subprocess
import sys
import os
import threading

import torch
from torch import nn

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template_string,
    request,
    url_for,
)


DATA_DIR = Path(__file__).resolve().parent

TRAIN_FILE = DATA_DIR / "train.csv"
MOVIE_MAP_FILE = DATA_DIR / "movie_map.csv"
DB_FILE = DATA_DIR / "feedback.db"
POSTER_FILE = DATA_DIR / "movie_posters.csv"
MODEL_FILE = DATA_DIR / "ncf_model.pth"
RETRAIN_FILE = DATA_DIR / "retrain_ncf.py"

TOP_K = 10
SHRINKAGE = 10.0

app = Flask(__name__)
app.secret_key = "cinematch-demo-local"



def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


train_rows = load_csv(TRAIN_FILE)
movie_rows = load_csv(MOVIE_MAP_FILE)

if not train_rows:
    raise ValueError("train.csv không có dữ liệu.")

if not movie_rows:
    raise ValueError("movie_map.csv không có dữ liệu.")

NUM_USERS = max(
    int(row["user_id"]) for row in train_rows
) + 1

NUM_MOVIES = max(
    int(row["encoded_movie_id"]) for row in movie_rows
) + 1

movie_titles = {
    int(row["encoded_movie_id"]): row["title"]
    for row in movie_rows
}

movie_posters = {}

print("\n========== POSTER DATA ==========")
print("Đường dẫn:", POSTER_FILE)
print("File tồn tại:", POSTER_FILE.exists())

if POSTER_FILE.exists():
    poster_rows = load_csv(POSTER_FILE)

    for row in poster_rows:
        poster_id = row.get(
            "encoded_movie_id", ""
        ).strip()

        poster_url = row.get(
            "poster_url", ""
        ).strip()

        if poster_id and poster_url:
            try:
                movie_posters[int(poster_id)] = poster_url
            except ValueError:
                print("Bỏ qua poster ID không hợp lệ:", poster_id)

print("Tổng số poster:", len(movie_posters))
print("Poster ID 0:", movie_posters.get(0))
print("Poster ID 1:", movie_posters.get(1))
print("================================\n")


seen_by_user = [set() for _ in range(NUM_USERS)]

for row in train_rows:
    user_id = int(row["user_id"])
    movie_id = int(row["movie_id"])

    seen_by_user[user_id].add(movie_id)


class NCF(nn.Module):

    def __init__(self, num_users, num_movies, embedding_size):
        super().__init__()

        self.user_gmf = nn.Embedding(
            num_users,
            embedding_size
        )

        self.movie_gmf = nn.Embedding(
            num_movies,
            embedding_size
        )

        self.user_mlp = nn.Embedding(
            num_users,
            embedding_size
        )

        self.movie_mlp = nn.Embedding(
            num_movies,
            embedding_size
        )

        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        self.output = nn.Linear(
            embedding_size + 32,
            1
        )

    def forward(self, user_ids, movie_ids):

        gmf_vector = (
            self.user_gmf(user_ids)
            * self.movie_gmf(movie_ids)
        )

        mlp_input = torch.cat(
            [
                self.user_mlp(user_ids),
                self.movie_mlp(movie_ids)
            ],
            dim=1
        )

        mlp_vector = self.mlp(mlp_input)

        combined = torch.cat(
            [gmf_vector, mlp_vector],
            dim=1
        )

        return self.output(combined).squeeze(1)

def load_ncf_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {MODEL_FILE}"
        )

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

    loaded_model.load_state_dict(
        checkpoint["state_dict"]
    )

    loaded_model.eval()

    return loaded_model


model = load_ncf_model()


def get_recommendations(user_id):

    with sqlite3.connect(DB_FILE) as connection:

        rows = connection.execute(
            """
            SELECT movie_id
            FROM feedback
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()

    rated_movies = {
        int(row[0]) for row in rows
    }

    excluded = seen_by_user[user_id] | rated_movies

    candidates = [
        movie_id
        for movie_id in range(NUM_MOVIES)
        if movie_id not in excluded
    ]

    ranked = []

    model.eval()

    with torch.inference_mode():

        for start in range(0, len(candidates), 4096):

            batch = candidates[start:start + 4096]

            users = torch.full(
                (len(batch),),
                user_id,
                dtype=torch.long,
            )

            movies = torch.tensor(
                batch,
                dtype=torch.long
            )

            scores = torch.sigmoid(
                model(users, movies)
            ).tolist()

            ranked.extend(
                {
                    "movie_id": movie_id,
                    "title": movie_titles.get(
                        movie_id,
                        "Unknown"
                    ),
                    "score": score,
                    "poster_url": movie_posters.get(
                        movie_id,
                        ""
                    ),
                }
                for movie_id, score in zip(batch, scores)
            )

    ranked.sort(
        key=lambda movie: movie["score"],
        reverse=True
    )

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
            for row in connection.execute(
                "PRAGMA table_info(feedback)"
            )
        }

        if "rating" not in columns:
            connection.execute(
                "ALTER TABLE feedback ADD COLUMN rating INTEGER"
            )

        if "created_at" not in columns:
            connection.execute(
                "ALTER TABLE feedback ADD COLUMN created_at TEXT"
            )


def feedback_rows_for_app():

    with sqlite3.connect(DB_FILE) as connection:

        row = connection.execute(
            "SELECT COUNT(*) FROM feedback"
        ).fetchone()

    return row[0]


def retrain_ncf_and_reload():

    global model

    if not RETRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {RETRAIN_FILE}"
        )

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [
            sys.executable,
            str(RETRAIN_FILE)
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        env=env,
    )

    if result.returncode != 0:

        error_message = (
            result.stderr or result.stdout
        )

        raise RuntimeError(
            error_message[-1000:]
        )

    model = load_ncf_model()

    return feedback_rows_for_app()

retrain_lock = threading.Lock()

retrain_pending = False

retrain_status_data = {
    "state": "idle",
    "message": "Chưa có tác vụ huấn luyện.",
}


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
                "message": (
                    f"NCF đã cập nhật từ {count} phản hồi."
                ),
            }

        except Exception as exc:

            app.logger.exception(
                "Huấn luyện NCF nền thất bại"
            )

            result = {
                "state": "error",
                "message": (
                    f"Huấn luyện NCF thất bại: {exc}"
                ),
            }

        with retrain_lock:

            if retrain_pending:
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

        threading.Thread(
            target=retrain_worker,
            daemon=True
        ).start()

        return True


PAGE = """
<!doctype html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="theme-color" content="#0b100d">
    <title>CineMatch — Khám phá phim dành cho bạn</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg:#0b0d10; --panel:#15171b; --panel-2:#202329;
            --text:#f4f4f2; --muted:#a7a9ad; --soft:#d7d8d5;
            --accent:#43d889; --accent-2:#168b58; --line:rgba(67,216,137,.12);
            --gold-glow:rgba(67,216,137,.18);
        }
        *{box-sizing:border-box}
        html{scroll-behavior:smooth}
        body{margin:0;min-height:100vh;color:var(--text);font-family:"Be Vietnam Pro",sans-serif;
            background:radial-gradient(ellipse at 80% 0%,rgba(22,139,88,.13),transparent 34%),var(--bg)}
        a{color:inherit;text-decoration:none} button,select{font:inherit}
        .container{width:min(1320px,calc(100% - 64px));margin:auto}
        .topbar{height:82px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line)}
        .brand{display:flex;align-items:center;gap:12px;font:800 22px Manrope,sans-serif;letter-spacing:-1px}
        .brand-mark{width:42px;height:42px;display:grid;place-items:center;border-radius:13px;color:#17120a;
            background:linear-gradient(145deg,#8ce8b0,var(--accent-2));box-shadow:0 7px 28px var(--gold-glow);font-size:18px}
        .brand-name span{color:var(--accent)}
        .nav{display:flex;gap:32px;color:#b2c0b6;font-size:13px;font-weight:600}
        .nav a{transition:color .2s}.nav a:hover{color:var(--accent)}
        .system-pill{display:flex;align-items:center;gap:9px;padding:10px 14px;border:1px solid var(--line);border-radius:999px;
            color:#dcebe0;background:#ffffff06;font-size:10px;font-weight:800;letter-spacing:1px}
        .system-dot{width:7px;height:7px;border-radius:50%;background:#9acb79;box-shadow:0 0 12px #9acb79}
        .hero{position:relative;isolation:isolate;min-height:440px;margin:28px 0 48px;display:flex;align-items:center;overflow:hidden;
            border:1px solid rgba(255,255,255,.13);border-radius:25px;background:#191c21;
            box-shadow:0 25px 75px rgba(0,0,0,.42)}

            .hero {
    position: relative;
    min-height: 520px;
    display: flex;
    align-items: center;
    padding: 20px 3%;
    background:
        linear-gradient(
            90deg,
            #050706 0%,
            rgba(5, 7, 6, 0.95) 25%,
            rgba(5, 7, 6, 0.55) 48%,
            rgba(5, 7, 6, 0.05) 100%
        ),
        url("/static/images/hero-banner.jpg") center/cover no-repeat;
}    
        .hero::before{content:"";position:absolute;inset:0;z-index:-2;background:url("https://images.unsplash.com/photo-1489599849927-2ee91c9693ba?auto=format&fit=crop&w=1800&q=85") center 42%/cover;opacity:.72}
        .hero::after{content:"";position:absolute;inset:0;z-index:-1;background:linear-gradient(90deg,#0b100d 0%,rgba(11,16,13,.96) 35%,rgba(11,16,13,.68) 64%,rgba(11,16,13,.20) 100%),linear-gradient(0deg,rgba(11,16,13,.68),transparent 55%)}
        .hero-content{max-width:720px;padding:58px 62px;position:relative}
        .eyebrow{display:inline-flex;align-items:center;gap:10px;color:var(--accent);font-size:10px;font-weight:800;letter-spacing:2.3px;text-transform:uppercase}
        .eyebrow::before{content:"";width:27px;height:1px;background:var(--accent)}
        h1{margin:20px 0 16px;font:800 clamp(42px,5.5vw,72px)/1.03 Manrope,sans-serif;letter-spacing:-3.8px}
        h1 span{color:var(--accent)}
        .hero-copy{max-width:530px;margin:0;color:#c4d0c7;font-size:14px;line-height:1.85}
        .hero-actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:29px}
        .btn{display:inline-flex;align-items:center;justify-content:center;gap:10px;padding:14px 19px;border:1px solid transparent;border-radius:10px;cursor:pointer;font-size:12px;font-weight:800;transition:transform .2s,filter .2s,background .2s}
        .btn:hover{transform:translateY(-2px);filter:brightness(1.08)}
        .btn-primary{color:#07130c;background:linear-gradient(120deg,#8ce8b0,#32bd78);box-shadow:0 8px 24px rgba(50,189,120,.22)}
        .btn-secondary{color:#edf7ef;background:#ffffff0d;border-color:#ffffff30}
        .hero-note{display:flex;gap:18px;flex-wrap:wrap;margin-top:30px;color:#b0beb5;font-size:11px}
        .hero-note strong{color:#a7efc3}
        .flash{margin:16px 0;padding:13px 16px;border:1px solid #8fbf7455;border-radius:10px;color:#d9f0cb;background:#8fbf7412;font-size:13px}
        .flash.error{border-color:#ed817155;color:#ffc8c2;background:#ed817112}
        #training-status{margin:14px 0}.status{padding:13px 16px;border:1px solid #8fbf7455;border-radius:10px;color:#d9f0cb;background:#8fbf7412;font-size:13px}
        .status.error{border-color:#ed817155;color:#ffc8c2;background:#ed817112}
        .section-head{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin:0 0 22px}
        .section-kicker{color:var(--accent);font-size:10px;font-weight:800;letter-spacing:2px;text-transform:uppercase}
        h2{margin:8px 0 0;font:800 30px Manrope,sans-serif;letter-spacing:-1.2px}
        .section-sub{margin-top:8px;color:var(--muted);font-size:12px}
        .profile-form{display:flex;align-items:center;gap:8px;padding:7px;border:1px solid var(--line);border-radius:12px;background:#ffffff08}
        .profile-form label{padding-left:8px;color:#b0beb5;font-size:10px;font-weight:800;letter-spacing:1px}
        select{min-width:0;padding:10px 12px;border:1px solid #ffffff15;border-radius:8px;outline:none;color:var(--text);background:#223128}
        .profile-form select{max-width:190px}
        .profile-form button{padding:10px 14px;border:0;border-radius:8px;color:#07130c;background:linear-gradient(120deg,#8ce8b0,#32bd78);font-size:11px;font-weight:800;cursor:pointer}
        .results-bar{display:flex;justify-content:space-between;gap:15px;margin:26px 0 15px;padding-bottom:13px;border-bottom:1px solid var(--line);color:var(--muted);font-size:11px}
        .results-bar strong{color:var(--accent)}
        .grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:22px;padding-bottom:52px}
        .movie-card{min-width:0;overflow:hidden;border:1px solid rgba(255,255,255,.10);border-radius:15px;background:#101114;transition:transform .25s,border-color .25s,box-shadow .25s}
        .movie-card:hover{transform:translateY(-7px);border-color:#43d88980;box-shadow:0 18px 42px #0009}
        .poster{position:relative;aspect-ratio:2/3;overflow:hidden;background:#08090b}
        .poster-image{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transition:transform .5s,filter .3s}
        .movie-card:hover .poster-image{transform:scale(1.07);filter:saturate(1.08)}
        .poster::after{content:"";position:absolute;inset:45% 0 0;background:linear-gradient(transparent,rgba(0,0,0,.48));pointer-events:none}
        .poster-symbol{position:absolute;inset:0;display:grid;place-items:center;color:#8ce8b0;font-size:42px}
        .poster-symbol[hidden]{display:none}
        .rank{position:absolute;z-index:2;top:12px;left:12px;padding:7px 10px;border:1px solid #ffffff35;border-radius:7px;color:#21190e;background:linear-gradient(120deg,#8ce8b0,#32bd78);font-size:10px;font-weight:900;box-shadow:0 4px 12px #0005}
        .movie-info{padding:14px;background:#101114}
        .movie-title{min-height:40px;color:#f2f2f0;font-size:13px;font-weight:800;line-height:1.5;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
        .score-row{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-top:9px;color:#a7a7aa;font-size:10px}
        .score{color:#72dfa3;font-weight:800;font-variant-numeric:tabular-nums}
        .rating-form{margin-top:13px;padding-top:12px;border-top:1px solid var(--line)}
        .rating-form select{width:100%;margin-bottom:8px;font-size:10px}
        .rating-form button{width:100%;padding:10px 7px;border:1px solid #42bd7b;border-radius:8px;color:#092014;background:linear-gradient(120deg,#8ce8b0,#32bd78);font-size:10px;font-weight:800;cursor:pointer;transition:background .2s,color .2s}
        .rating-form button:hover{color:#06170d;background:linear-gradient(120deg,#a5f1c4,#48d18c)}
        .empty{padding:48px 20px;text-align:center;color:var(--muted);border:1px dashed var(--line);border-radius:15px}.empty .icon{margin-bottom:12px;font-size:36px}
        .model-panel{display:grid;grid-template-columns:1fr auto;align-items:center;gap:22px;margin:0 0 42px;padding:24px 26px;border:1px solid #43d88935;border-radius:16px;background:linear-gradient(110deg,#43d88912,#ffffff04)}
        .model-panel strong{display:block;font:800 16px Manrope,sans-serif}.model-panel p{margin:7px 0 0;color:var(--muted);font-size:11px;line-height:1.75}
        .model-tag{padding:10px 13px;border:1px solid #43d88955;border-radius:9px;color:#72dfa3;background:#43d88914;font-size:11px;font-weight:900;white-space:nowrap}
        footer{display:flex;justify-content:space-between;gap:15px;padding:22px 0 30px;border-top:1px solid var(--line);color:#819087;font-size:10px}
        @media(max-width:1050px){.grid{grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}.hero{min-height:400px}}
        @media(max-width:760px){.container{width:calc(100% - 32px)}.nav{display:none}.hero{min-height:390px}.hero-content{padding:42px 30px}.section-head{align-items:flex-start;flex-direction:column}.grid{grid-template-columns:repeat(3,minmax(0,1fr));gap:13px}.model-panel{grid-template-columns:1fr}}
        @media(max-width:520px){.topbar{height:70px}.brand{font-size:19px}.system-pill{font-size:9px;padding:8px 10px}.hero{margin:18px 0 36px;min-height:420px}.hero-content{padding:32px 22px}h1{font-size:46px;letter-spacing:-2.7px}.hero-copy{font-size:12px}.hero-note{gap:10px}.profile-form{width:100%;flex-wrap:wrap}.profile-form label{width:100%;padding:3px 5px}.profile-form select{flex:1;max-width:none}.grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.movie-info{padding:10px}.movie-title{font-size:12px}.results-bar{font-size:10px}.model-panel{padding:19px}footer{flex-direction:column}}
    </style>
</head>
<body>
<div class="container">
    <header class="topbar">
        <a class="brand" href="/">
            <div class="brand-mark">▶</div>
            <div class="brand-name">Cine<span>Match</span></div>
        </a>
        <nav class="nav">
            <a href="/">Trang chủ</a>
            <a href="#recommendations">Khám phá phim</a>
            <a href="#about-model">Công nghệ</a>
        </nav>
        <div class="system-pill"><span class="system-dot"></span> NEURAL RECOMMENDER</div>
    </header>

    {% with messages = get_flashed_messages(with_categories=true) %}
        {% for category, message in messages %}
            <div class="flash {{ category }}">{{ message }}</div>
        {% endfor %}
    {% endwith %}
    <div id="training-status" class="status" hidden></div>

    <section class="hero">
        <div class="hero-content">
            <div class="eyebrow">MovieLens · Personalized discovery</div>
            <h1>Điện ảnh dành riêng<br>cho <span>gu của bạn.</span></h1>
            <p class="hero-copy">
                Khám phá những bộ phim có thể bạn sẽ yêu thích. CineMatch phân tích
                lịch sử tương tác và đánh giá để cá nhân hóa danh sách đề xuất bằng
                mô hình Neural Collaborative Filtering.
            </p>
            <div class="hero-actions">
                <a class="btn btn-primary" href="#recommendations">Khám phá phim <span>↗</span></a>
                <a class="btn btn-secondary" href="#about-model">Tìm hiểu công nghệ</a>
            </div>
            <div class="hero-note">
                <span><strong>1.682</strong> tựa phim</span>
                <span>•</span>
                <span><strong>943</strong> người dùng</span>
                <span>•</span>
                <span><strong>NCF</strong> recommendation</span>
            </div>
        </div>
    </section>

    <section id="recommendations">
        <div class="section-head">
            <div>
                <div class="section-kicker">Your personal selection</div>
                <h2>Phim dành cho bạn</h2>
                <div class="section-sub">Được xếp hạng dựa trên dự đoán của Neural Collaborative Filtering</div>
            </div>
            <form class="profile-form" method="get" action="/">
                <label for="user_id">HỒ SƠ NGƯỜI DÙNG</label>
                <select id="user_id" name="user_id">
                    {% for uid in user_ids %}
                        <option value="{{ uid }}" {% if uid == user_id %}selected{% endif %}>Người dùng {{ uid }}</option>
                    {% endfor %}
                </select>
                <button type="submit">Áp dụng ↗</button>
            </form>
        </div>

        <div class="results-bar">
            <span>Đang xem đề xuất của hồ sơ <strong>#{{ user_id }}</strong></span>
            <span><strong>TOP {{ recommendations|length }}</strong> · ĐỀ XUẤT</span>
        </div>

        {% if recommendations %}
            <div class="grid">
                {% for movie in recommendations %}
                    <article class="movie-card">
                        <div class="poster">
                            {% if movie.poster_url %}
                                <img class="poster-image" src="{{ movie.poster_url }}"
                                     alt="Poster {{ movie.title }}" loading="lazy"
                                     onerror="this.hidden=true; this.nextElementSibling.hidden=false;">
                            {% endif %}
                            <span class="poster-symbol" {% if movie.poster_url %}hidden{% endif %}>🎬</span>
                            <span class="rank">TOP {{ loop.index }}</span>
                        </div>
                        <div class="movie-info">
                            <div class="movie-title" title="{{ movie.title }}">{{ movie.title }}</div>
                            <div class="score-row">
                                <span>Điểm phù hợp</span>
                                <span class="score">{{ "%.3f"|format(movie.score) }}</span>
                            </div>
                            <form class="rating-form" method="post" action="/feedback">
                                <input type="hidden" name="user_id" value="{{ user_id }}">
                                <input type="hidden" name="movie_id" value="{{ movie.movie_id }}">
                                <select name="rating" required aria-label="Chọn số sao">
                                    <option value="">✨ Đánh giá phim</option>
                                    <option value="1">⭐ (1 sao - Tệ)</option>
                                    <option value="2">⭐⭐ (2 sao - Tạm)</option>
                                    <option value="3">⭐⭐⭐ (3 sao - Khá)</option>
                                    <option value="4">⭐⭐⭐⭐ (4 sao - Tốt)</option>
                                    <option value="5">⭐⭐⭐⭐⭐ (5 sao - Rất tốt)</option>
                                </select>
                                <button type="submit">Gửi đánh giá</button>
                            </form>
                        </div>
                    </article>
                {% endfor %}
            </div>
        {% else %}
            <div class="empty"><div class="icon">🎞️</div>Chưa có phim phù hợp để gợi ý cho hồ sơ này.</div>
        {% endif %}
    </section>

    <section class="model-panel" id="about-model">
        <div>
            <strong>Công nghệ đứng sau CineMatch</strong>
            <p>Neural Collaborative Filtering kết hợp Generalized Matrix Factorization (GMF) và Multi-Layer Perceptron (MLP).<br>
            Đánh giá của người dùng được lưu lại và sử dụng trong lượt huấn luyện cập nhật mô hình.</p>
        </div>
        <div class="model-tag">NCF · GMF + MLP</div>
    </section>

    <footer>
        <span>© CineMatch · Đồ án hệ thống gợi ý phim</span>
        <span>Dữ liệu MovieLens · Phản hồi lưu trữ cục bộ</span>
    </footer>
</div>
<script>
async function updateTrainingStatus() {
    const box = document.getElementById("training-status");
    try {
        const response = await fetch("/training-status");
        const data = await response.json();
        if (["running", "success", "error"].includes(data.state)) {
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
        user_id = int(
            request.args.get("user_id", "10")
        )

    except ValueError:
        user_id = 10

    user_id = max(
        0,
        min(user_id, NUM_USERS - 1)
    )

    recommendations = get_recommendations(user_id)

    print("\n========== TOP 10 POSTER CHECK ==========")

    for movie in recommendations:

        print(
            f"ID: {movie['movie_id']} | "
            f"Tên: {movie['title']} | "
            f"Có poster: {bool(movie['poster_url'])}"
        )

    print("=========================================\n")

    return render_template_string(
        PAGE,
        user_id=user_id,
        user_ids=range(NUM_USERS),
        recommendations=recommendations,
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
            (
                user_id,
                movie_id,
                label,
                rating
            ),
        )


    started = schedule_retrain()


    if started:

        flash(
            f"Đã lưu đánh giá {rating} sao. "
            "NCF đang huấn luyện nền.",
            "success",
        )

    else:

        flash(
            f"Đã lưu đánh giá {rating} sao. "
            "NCF đang huấn luyện; phản hồi này "
            "sẽ được đưa vào lượt cập nhật tiếp theo.",
            "success",
        )


    return redirect(
        url_for("home", user_id=user_id)
    )

@app.route("/training-status")
def training_status():

    with retrain_lock:

        return jsonify(
            retrain_status_data.copy()
        )

if __name__ == "__main__":

    init_database()

    print("Mở trình duyệt tại http://127.0.0.1:5000")

    app.run(
        debug=False
    )
