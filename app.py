import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

FEATURES = ['valence', 'energy', 'danceability', 'acousticness', 'instrumentalness',
            'liveness', 'speechiness', 'loudness', 'tempo']
LANGS = ['Hindi', 'Tamil', 'Telugu', 'Malayalam']
MOODS = {
    'happy':     {'valence': 0.8, 'energy': 0.7, 'danceability': 0.7},
    'sad':       {'valence': 0.2, 'energy': 0.3, 'acousticness': 0.7},
    'calm':      {'valence': 0.5, 'energy': 0.2, 'acousticness': 0.8},
    'energetic': {'valence': 0.6, 'energy': 0.9, 'danceability': 0.7},
}

st.set_page_config(page_title="Mood-Aware Music Recommender", page_icon="🎵")


@st.cache_data
def load():
    df = pd.read_csv('spotify_tracks.csv')
    df = df[df['language'].isin(LANGS)]
    valid = ((df[FEATURES].drop(columns='loudness') != -1).all(axis=1)
             & (df['loudness'] > -60) & (df['tempo'] > 0))
    df = (df[valid].sort_values('popularity', ascending=False)
          .drop_duplicates(subset=['track_name', 'artist_name'])
          .reset_index(drop=True))
    X = MinMaxScaler().fit_transform(df[FEATURES])
    return df, X, X - X.mean(axis=0)


df, X, Xc = load()
base = (df['track_name'].str.lower()
        .str.replace(r'\(.*?\)|\[.*?\]| - .*', '', regex=True).str.strip())
main = df['artist_name'].str.split(', ').str[0]
junk = df['track_name'].str.contains(
    r'mashup|remix|lofi|lo-fi|slowed|reverb|jukebox', case=False)
labels = df['track_name'] + " — " + df['artist_name'].fillna('')

st.title("🎵 Mood-Aware Music Recommender")
st.write("Pick songs you like, choose a mood, and discover new songs.")

liked = st.multiselect("Songs you like (type to search)",
                       df.index, format_func=lambda i: labels[i])
mood = st.selectbox("Mood", ['any'] + list(MOODS), format_func=str.title)
langs = st.multiselect("Language", LANGS, default=['Hindi'])
discover = st.checkbox("Discover mode (less popular songs)")
min_pop = st.slider("Minimum popularity", 0, 80, 20, disabled=discover)
skipped = st.multiselect("Songs to skip (similar songs are ranked lower)",
                         df.index, format_func=lambda i: labels[i])
smooth = st.checkbox("Smooth playlist (order by energy)")

if st.button("Recommend songs", type="primary"):
    if not liked:
        st.warning("Please select at least one song.")
        st.stop()
    u = Xc[liked].mean(axis=0, keepdims=True)
    share = df.loc[liked, 'language'].value_counts(normalize=True)
    score = (0.5 * cosine_similarity(u, Xc)[0]
             + 0.5 * df['language'].map(share).fillna(0).to_numpy())
    if mood != 'any':
        target = MOODS[mood]
        cols = [FEATURES.index(f) for f in target]
        dist = np.linalg.norm(X[:, cols] - np.array(list(target.values())), axis=1)
        score = 0.5 * score + 0.5 * (1 - dist / np.sqrt(len(cols)))

    if skipped:
        v = Xc[skipped].mean(axis=0, keepdims=True)
        score = score - 0.05 * np.clip(cosine_similarity(v, Xc)[0], 0, None)

    pop = df['popularity'] < 20 if discover else df['popularity'] >= min_pop
    keep = (~junk) & pop & df['language'].isin(langs)
    keep &= ~df.index.isin(skipped + liked)
    keep &= ~base.isin(base.loc[liked])
    r = df[keep].assign(score=score[keep.to_numpy()]).sort_values('score', ascending=False)
    r = r[~base.loc[r.index].duplicated()]
    r = r[r.groupby(main.loc[r.index]).cumcount() < 2].head(10)
    if smooth:
        r = r.assign(energy=df.loc[r.index, 'energy']).sort_values('energy')

    if r.empty:
        st.info("No songs found. Lower the popularity or change the language.")
    else:
        table = r[['track_name', 'artist_name', 'language', 'popularity']]
        table.columns = ['Song', 'Artist', 'Language', 'Popularity']
        st.table(table.set_index('Song'))
