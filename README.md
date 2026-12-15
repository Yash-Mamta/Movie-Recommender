# Reel Finder

Reel Finder is a content-based movie discovery app built with Streamlit. Its sample catalog is included in `app.py`, so there is no external dataset, database, or API key to configure.

## Run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Features

- Build a taste profile from up to five favorite movies. Recommendations compare genres, director names, and plot descriptions with TF-IDF and cosine similarity.
- Browse the catalog by title, plot, director, or genre; narrow it by genre, rating, and release year.
- View each movie's year, genres, director, summary, rating, and (where available) poster.
- Run locally without accounts, API keys, or a remote movie database. Poster images are loaded from their configured image URLs when available.

## Project files

- `app.py` — catalog, recommender, and Streamlit interface.
- `requirements.txt` — Python dependencies.

The built-in catalog is a curated demo set, not a live or comprehensive film database. Add entries to the `MOVIES` list to expand it; poster URLs can be added to `POSTERS`.
