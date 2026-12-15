# Reel Finder

This repository contains two Streamlit apps:

- **Reel Finder** — a content-based movie discovery app. Its sample catalog is included in `app.py`; no API key or external movie database is needed.
- **AI Chat** — a general-purpose assistant with streamed answers, multiple local conversations, model and reasoning controls, custom assistant instructions, and Markdown export.

## Run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To start the chatbot instead:

```powershell
python -m streamlit run chatbot.py
```

## AI Chat setup

Enter an OpenAI API key in the chatbot's sidebar, or set it before starting the app:

```powershell
$env:OPENAI_API_KEY = "your_api_key_here"
python -m streamlit run chatbot.py
```

The key is kept in the app session and is not written to the repository. Chat transcripts are saved to `chat_history.json` beside the app so conversations persist between restarts; `.gitignore` keeps that file out of Git. The chatbot sends conversation messages to the OpenAI API to produce answers, so API usage may incur charges.

## Features

- Build a taste profile from up to five favorite movies. Recommendations compare genres, director names, and plot descriptions with TF-IDF and cosine similarity.
- Browse the catalog by title, plot, director, or genre; narrow it by genre, rating, and release year.
- View each movie's year, genres, director, summary, rating, and (where available) poster.
- Reel Finder runs locally without accounts or an API key. Poster images are loaded from their configured image URLs when available.
- AI Chat supports separate conversations, streaming, clearing or deleting a chat, custom instructions, model and reasoning controls, and Markdown transcript export.
- AI Chat uses the OpenAI Responses API. Select among GPT-6 Luna, GPT-6.2 Sol, and GPT-6.3 Astra in the sidebar; model access depends on the API account.

## Project files

- `app.py` — movie catalog, recommender, and Streamlit interface.
- `chatbot.py` — AI chat interface and local conversation history.
- `requirements.txt` — Python dependencies for both apps.

The built-in catalog is a curated demo set, not a live or comprehensive film database. Add entries to the `MOVIES` list to expand it; poster URLs can be added to `POSTERS`.
