from pathlib import Path
import csv
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
MOVIE_MAP_FILE = BASE_DIR / "movie_map.csv"
OUTPUT_FILE = BASE_DIR / "movie_posters.csv"

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "babu-thomas/movielens-posters/master/movie_poster.csv"
)

def main():
    if not MOVIE_MAP_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay {MOVIE_MAP_FILE.name}. "
            "Hay dat script trong cung thu muc voi movie_map.csv."
        )

    print("Dang tai danh sach poster MovieLens 100K...")
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "CineMatch-MoviePoster-Builder/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        source_text = response.read().decode("utf-8-sig")

    # Nguon dung MovieLens movie_id goc (bat dau tu 1).
    # movie_map.csv cua project co original_movie_id va encoded_movie_id.
    poster_by_original_id = {}
    for row in csv.reader(source_text.splitlines()):
        if len(row) >= 2:
            original_id = row[0].strip()
            poster_url = row[1].strip()
            if original_id.isdigit() and poster_url.startswith(("http://", "https://")):
                poster_by_original_id[int(original_id)] = poster_url

    output_rows = []
    with MOVIE_MAP_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"encoded_movie_id", "original_movie_id", "title"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "movie_map.csv can co cac cot: "
                "encoded_movie_id, original_movie_id, title"
            )

        for row in reader:
            encoded_id = int(row["encoded_movie_id"])
            original_id = int(row["original_movie_id"])
            output_rows.append({
                "encoded_movie_id": encoded_id,
                "poster_url": poster_by_original_id.get(original_id, "")
            })

    output_rows.sort(key=lambda item: item["encoded_movie_id"])

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["encoded_movie_id", "poster_url"]
        )
        writer.writeheader()
        writer.writerows(output_rows)

    found = sum(bool(row["poster_url"]) for row in output_rows)
    missing = len(output_rows) - found

    print("\nHOAN TAT!")
    print(f"Tong so phim: {len(output_rows)}")
    print(f"Co URL poster: {found}")
    print(f"Chua co URL poster: {missing}")
    print(f"Da tao file: {OUTPUT_FILE}")
    print("\nLuu y: URL poster duoc tong hop tu mot bo du lieu cong dong cu.")
    print("Mot so anh IMDb cu co the khong con truy cap duoc.")

if __name__ == "__main__":
    main()
