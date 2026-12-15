"""A small, self-contained movie discovery and recommendation app."""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MOVIES = [
    ("The Shawshank Redemption", 1994, "Drama", "A banker sentenced to life in prison builds a friendship and quietly plans for a future beyond the walls.", "Frank Darabont", 9.3),
    ("The Godfather", 1972, "Crime, Drama", "The aging head of a powerful crime family hands control to his reluctant son.", "Francis Ford Coppola", 9.2),
    ("The Dark Knight", 2008, "Action, Crime, Drama", "Batman faces a brilliant criminal whose campaign of chaos tests the limits of justice.", "Christopher Nolan", 9.0),
    ("The Lord of the Rings: The Fellowship of the Ring", 2001, "Adventure, Fantasy", "A young hobbit begins a dangerous journey to destroy a powerful ring and save Middle-earth.", "Peter Jackson", 8.9),
    ("Pulp Fiction", 1994, "Crime, Drama", "Interconnected stories of small-time criminals unfold across the streets of Los Angeles.", "Quentin Tarantino", 8.9),
    ("Forrest Gump", 1994, "Drama, Romance", "A kind-hearted man recounts a life that carries him through defining moments in American history.", "Robert Zemeckis", 8.8),
    ("Inception", 2010, "Action, Adventure, Sci-Fi", "A skilled thief enters people's dreams to plant an idea in a final, high-stakes job.", "Christopher Nolan", 8.8),
    ("The Matrix", 1999, "Action, Sci-Fi", "A programmer discovers that reality is a simulation and joins a rebellion against its controllers.", "Lana Wachowski", 8.7),
    ("Goodfellas", 1990, "Biography, Crime, Drama", "A young man rises through the ranks of a New York crime family and sees the cost of that life.", "Martin Scorsese", 8.7),
    ("Interstellar", 2014, "Adventure, Drama, Sci-Fi", "A team of explorers travels through a wormhole in search of a home for humanity.", "Christopher Nolan", 8.7),
    ("Spirited Away", 2001, "Animation, Adventure, Fantasy", "A young girl enters a world of spirits and must find courage to free her parents.", "Hayao Miyazaki", 8.6),
    ("Parasite", 2019, "Comedy, Drama, Thriller", "A struggling family becomes entangled with a wealthy household in a scheme that spirals out of control.", "Bong Joon-ho", 8.5),
    ("The Green Mile", 1999, "Crime, Drama, Fantasy", "A prison guard encounters a gentle, extraordinary inmate on death row.", "Frank Darabont", 8.6),
    ("Back to the Future", 1985, "Adventure, Comedy, Sci-Fi", "A teenager travels to the past in a time machine and must make sure his parents meet.", "Robert Zemeckis", 8.5),
    ("Whiplash", 2014, "Drama, Music", "An ambitious drummer pushes himself to the limit under the punishing eye of a demanding instructor.", "Damien Chazelle", 8.5),
    ("The Lion King", 1994, "Adventure, Animation, Drama", "A young lion prince must reclaim his home and take his place in the circle of life.", "Roger Allers", 8.5),
    ("The Grand Budapest Hotel", 2014, "Adventure, Comedy, Crime", "A hotel concierge and his protégé become caught up in a stolen painting and a family dispute.", "Wes Anderson", 8.1),
    ("Get Out", 2017, "Horror, Mystery, Thriller", "A photographer's weekend visit to meet his girlfriend's family takes a deeply unsettling turn.", "Jordan Peele", 7.8),
    ("Mad Max: Fury Road", 2015, "Action, Adventure, Sci-Fi", "Two rebels race across a desert wasteland while fleeing a tyrant and his army.", "George Miller", 8.1),
    ("Eternal Sunshine of the Spotless Mind", 2004, "Drama, Romance, Sci-Fi", "A couple undergoes a procedure to erase memories of their relationship and reconsiders what they shared.", "Michel Gondry", 8.3),
    ("The Social Network", 2010, "Biography, Drama", "A college student's creation of a social network brings success, conflict, and legal battles.", "David Fincher", 7.8),
    ("Coco", 2017, "Adventure, Animation, Family", "A young musician enters the land of the dead to uncover his family's history.", "Lee Unkrich", 8.4),
    ("Arrival", 2016, "Drama, Mystery, Sci-Fi", "A linguist works to communicate with visitors from beyond Earth as global tensions rise.", "Denis Villeneuve", 7.9),
    ("Knives Out", 2019, "Comedy, Crime, Mystery", "A detective investigates a novelist's death amid a family full of suspects.", "Rian Johnson", 7.9),
    ("Toy Story", 1995, "Adventure, Animation, Comedy", "A cowboy doll feels threatened when a flashy new space toy arrives in a boy's room.", "John Lasseter", 8.3),
    ("Jurassic Park", 1993, "Adventure, Sci-Fi, Thriller", "Visitors to a theme park of cloned dinosaurs fight to survive after the security systems fail.", "Steven Spielberg", 8.2),
    ("La La Land", 2016, "Comedy, Drama, Music", "An aspiring actor and a jazz musician pursue their dreams while falling in love in Los Angeles.", "Damien Chazelle", 8.0),
    ("The Princess Bride", 1987, "Adventure, Comedy, Fantasy", "A farmhand sets out to reunite with his true love in a fairytale of pirates and daring rescues.", "Rob Reiner", 8.0),
    ("Dune: Part Two", 2024, "Action, Adventure, Drama", "Paul Atreides joins the Fremen and seeks justice while facing a choice between love and the fate of the universe.", "Denis Villeneuve", 8.5),
    ("Paddington 2", 2017, "Adventure, Comedy, Family", "A polite bear searches for the perfect gift and is caught up in a case of mistaken identity.", "Paul King", 7.8),
]

# Remote theatrical poster artwork. Missing titles simply keep the text-first card.
# These direct image links are loaded by the viewer's browser.
POSTERS = {
    "The Shawshank Redemption": "https://www.impawards.com/1994/posters/shawshank_redemption_ver3_xlg.jpg",
    "The Godfather": "https://filmartgallery.com/cdn/shop/files/The-Godfather-Vintage-Movie-Poster-Original_92cdf49b_5000x.jpg?v=1771761125",
    "The Dark Knight": "https://filmartgallery.com/cdn/shop/files/The-Dark-Knight-Vintage-Movie-Poster-Original_96d3cfa1_5000x.jpg?v=1773198168",
    "The Lord of the Rings: The Fellowship of the Ring": "https://www.impawards.com/2001/posters/lord_of_the_rings_the_fellowship_of_the_ring_ver1_xlg.jpg",
    "Pulp Fiction": "https://www.impawards.com/1994/posters/pulp_fiction_ver2_xlg.jpg",
    "Forrest Gump": "https://pics.filmaffinity.com/Forrest_Gump-212765827-large.jpg",
    "Inception": "https://artofthemovies.co.uk/cdn/shop/files/inception_advance_SD18120_B-731214_920c5dfe-8d66-47c7-af74-11b98a83ebbf_1024x1024%402x.jpg?v=1737545739",
    "The Matrix": "https://images.squarespace-cdn.com/content/v1/5ef39ba2909bf936034233da/1593037171146-7C6NKU2VV4QK6TS3CBUO/TheMatrix.jpg",
    "Back to the Future": "https://thedigitalbits.com/media/k2/items/cache/a60f95e6048a6076bc6ca88177633fab_L.jpg",
    "The Lion King": "https://image.tmdb.org/t/p/w440_and_h660_face/irU8pSAV1oB9CktQmc8Ipvqr8dJ.jpg",
}


@st.cache_resource
def build_recommender():
    catalog = pd.DataFrame(MOVIES, columns=["title", "year", "genres", "overview", "director", "rating"])
    catalog["poster"] = catalog["title"].map(POSTERS)
    catalog["features"] = (
        catalog["genres"].str.replace(", ", " ", regex=False) + " "
        + catalog["director"].str.replace(" ", "", regex=False) + " "
        + catalog["overview"]
    )
    vectors = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(catalog["features"])
    return catalog, vectors, cosine_similarity(vectors)


st.set_page_config(page_title="Reel Finder", page_icon="🎬", layout="wide")
catalog, movie_vectors, similarities = build_recommender()


def poster_markup(movie):
    if isinstance(movie.poster, str) and movie.poster:
        return f"<img class='movie-poster' src='{movie.poster}' alt='Movie poster for {movie.title}' loading='lazy'>"
    return ""

st.markdown("""
<style>
    .stApp { background: #10131c; color: #f5f5f7; }
    .block-container { max-width: 1180px; padding-top: 2.5rem; }
    .hero { padding: 2rem 2.2rem; border: 1px solid #2d3242; border-radius: 20px;
        background: linear-gradient(120deg, #20263a, #171a27); margin-bottom: 1.5rem; }
    .hero h1 { margin: 0; font-size: 2.6rem; }
    .hero p { color: #bec3d1; margin: .5rem 0 0; }
    .movie-card { background: #1a1e2b; border: 1px solid #2d3242; border-radius: 14px;
        padding: 1rem; min-height: 190px; margin-bottom: .8rem; overflow: hidden; }
    .movie-card h3 { font-size: 1.05rem; margin: .4rem 0; }
    .movie-meta { color: red; font-size: .88rem; }
    .movie-rating { color: blue; font-weight: 700; }
    .movie-poster { width: 100%; height: 210px; display: block; object-fit: cover;
        object-position: center 20%; border-radius: 9px; margin-bottom: .75rem; background: #252b3a; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>🎬 Reel Finder</h1><p>Discover a film for tonight, or find movies with a similar story and feel.</p></div>", unsafe_allow_html=True)

recommend_tab, browse_tab = st.tabs(["✨ Find similar movies", "🍿 Browse the catalog"])

with recommend_tab:
    left, right = st.columns([1, 2])
    with left:
        selected_titles = st.multiselect(
            "Pick one or more movies you like",
            catalog["title"].tolist(),
            default=["The Matrix"],
            max_selections=5,
            help="Combining a few favorites creates a more useful taste profile.",
        )
        count = st.slider("How many suggestions?", min_value=3, max_value=8, value=5)
        st.caption("Suggestions compare plot descriptions, genres, and directors.")

    if selected_titles:
        selected_indices = catalog.index[catalog["title"].isin(selected_titles)].to_numpy()
        # Average the selected TF-IDF vectors so one favorite does not dominate the profile.
        taste_profile = np.asarray(movie_vectors[selected_indices].mean(axis=0))
        scores = cosine_similarity(taste_profile, movie_vectors).ravel()
        scores[selected_indices] = -1
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (scores[index], catalog.iloc[index]["rating"]),
            reverse=True,
        )[:count]
        recommendations = catalog.iloc[ranked_indices]
    else:
        recommendations = catalog.iloc[0:0]
    with right:
        if selected_titles:
            if len(selected_titles) == 1:
                st.subheader(f"Because you picked {selected_titles[0]}")
            else:
                st.subheader("Picked for your movie taste")
                st.caption("Your profile: " + " · ".join(selected_titles))
            for _, movie in recommendations.iterrows():
                poster = poster_markup(movie)
                st.markdown(
                    f"<div class='movie-card'>{poster}<span class='movie-rating'>★ {movie.rating:.1f}</span>"
                    f"<h3>{movie.title} <span class='movie-meta'>({movie.year})</span></h3>"
                    f"<div class='movie-meta'>{movie.genres} · Directed by {movie.director}</div>"
                    f"<p>{movie.overview}</p></div>", unsafe_allow_html=True
                )
        else:
            st.info("Choose at least one movie to build your recommendations.")

with browse_tab:
    available_genres = sorted({genre.strip() for row in catalog["genres"] for genre in row.split(",")})
    filters = st.columns([1.4, 2, 1, 1])
    query = filters[0].text_input("Search titles and stories", placeholder="Try 'space' or 'family'")
    chosen_genres = filters[1].multiselect("Filter by genre", available_genres)
    min_rating = filters[2].number_input("Minimum rating", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    year_min, year_max = int(catalog["year"].min()), int(catalog["year"].max())
    year_range = filters[3].select_slider("Release years", options=list(range(year_min, year_max + 1)), value=(year_min, year_max))
    searchable = catalog["title"] + " " + catalog["overview"] + " " + catalog["director"] + " " + catalog["genres"]
    visible = catalog[(catalog["rating"] >= min_rating) & catalog["year"].between(*year_range)]
    if chosen_genres:
        visible = visible[visible["genres"].apply(lambda row: any(g in row.split(", ") for g in chosen_genres))]
    if query.strip():
        visible = visible[searchable.loc[visible.index].str.contains(query.strip(), case=False, regex=False)]
    visible = visible.sort_values(["rating", "title"], ascending=[False, True])
    st.caption(f"Showing {len(visible)} of {len(catalog)} movies")
    cols = st.columns(3)
    for position, (_, movie) in enumerate(visible.iterrows()):
        with cols[position % 3]:
            poster = poster_markup(movie)
            st.markdown(
                f"<div class='movie-card'>{poster}<span class='movie-rating'>★ {movie.rating:.1f}</span>"
                f"<h3>{movie.title} <span class='movie-meta'>({movie.year})</span></h3>"
                f"<div class='movie-meta'>{movie.genres}</div><p>{movie.overview}</p></div>",
                unsafe_allow_html=True,
            )
