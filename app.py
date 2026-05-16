from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import os
import zipfile
import requests
from io import BytesIO
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

app = Flask(__name__)

ratings = None
movies = None
collab_model = None
content_model = None
hybrid_model = None

def load_movielens():
    global ratings, movies
    
    if not os.path.exists("data/ml-100k"):
        print("Downloading MovieLens 100k...")
        url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        resp = requests.get(url)
        with zipfile.ZipFile(BytesIO(resp.content)) as z:
            z.extractall("data/")
    
    ratings = pd.read_csv(
        "data/ml-100k/u.data", sep='\t', header=None,
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    )
    
    column_names = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url']
    
    genre_names = ['unknown', 'Action', 'Adventure', 'Animation', 'Children\'s', 'Comedy', 'Crime', 
                   'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 
                   'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
    column_names.extend(genre_names)
    
    movies = pd.read_csv(
        "data/ml-100k/u.item", sep='|', encoding='latin-1', header=None,
        names=column_names
    )
    
    keep_columns = ['movie_id', 'title'] + genre_names
    movies = movies[keep_columns]
    
    movies['title'] = movies['title'].str.replace(r'http.*$', '', regex=True).str.strip()
    
    print(f"Loaded {len(ratings)} ratings, {len(movies)} movies")
    
    return ratings, movies

class CollaborativeFilter:
    def __init__(self, ratings, movies):
        self.ratings = ratings
        self.movies = movies
        self.item_similarity = None
        self.user_item_matrix = None
        self._build_matrix()
        self._compute_similarity()
    
    def _build_matrix(self):
        self.user_item_matrix = self.ratings.pivot(
            index='user_id', columns='movie_id', values='rating'
        ).fillna(0)
        self.matrix_sparse = csr_matrix(self.user_item_matrix.values)
    
    def _compute_similarity(self):
        self.item_similarity = cosine_similarity(self.matrix_sparse.T)
        self.item_sim_df = pd.DataFrame(
            self.item_similarity,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )
    
    def recommend_for_user(self, user_id, top_n=10):
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0].index.tolist()
        
        # Get weighted similarity scores for all movies
        scores = {}
        for movie in rated_movies:
            sim_scores = self.item_sim_df[movie]
            rating = user_ratings[movie]
            for other_movie in sim_scores.index:
                if other_movie not in rated_movies:
                    scores[other_movie] = scores.get(other_movie, 0) + sim_scores[other_movie] * rating
        
        # Sort and return top_n
        rec_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        rec_ids = [int(mid) for mid, _ in rec_movies]
        return self.movies[self.movies['movie_id'].isin(rec_ids)][['movie_id', 'title']].to_dict('records')

class ContentBasedFilter:
    def __init__(self, movies):
        self.movies = movies
        self.genre_columns = [col for col in movies.columns if col not in ['movie_id', 'title']]
        self.genre_matrix = movies[self.genre_columns].values
        self.similarity = cosine_similarity(self.genre_matrix)
        self.sim_df = pd.DataFrame(
            self.similarity,
            index=movies['movie_id'],
            columns=movies['movie_id']
        )
    
    def recommend_similar_movies(self, movie_id, top_n=10):
        if movie_id not in self.sim_df.index:
            return []
        sim_scores = self.sim_df[movie_id].sort_values(ascending=False)[1:top_n+1]
        rec_ids = sim_scores.index.tolist()
        return self.movies[self.movies['movie_id'].isin(rec_ids)][['movie_id', 'title']].to_dict('records')
    
    def recommend_for_user(self, user_rated_movies, top_n=10):
        if not user_rated_movies:
            return []
        liked_genres = self.movies[self.movies['movie_id'].isin(user_rated_movies)][self.genre_columns].mean(axis=0)
        sims = cosine_similarity([liked_genres], self.genre_matrix)[0]
        sim_indices = np.argsort(sims)[::-1]
        rec_ids = []
        for idx in sim_indices:
            mid = self.movies.iloc[idx]['movie_id']
            if mid not in user_rated_movies and len(rec_ids) < top_n:
                rec_ids.append(mid)
        return self.movies[self.movies['movie_id'].isin(rec_ids)][['movie_id', 'title']].to_dict('records')

class HybridRecommender:
    def __init__(self, collab, content, weights=(0.7, 0.3)):
        self.collab = collab
        self.content = content
        self.w_collab, self.w_content = weights
    
    def recommend_for_user(self, user_id, top_n=10):
        user_ratings = self.collab.user_item_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0].index.tolist()
        
        collab_recs = self.collab.recommend_for_user(user_id, top_n * 2)
        collab_dict = {rec['movie_id']: (top_n - idx) for idx, rec in enumerate(collab_recs)}
        
        content_recs = self.content.recommend_for_user(rated_movies, top_n * 2)
        content_dict = {rec['movie_id']: (top_n - idx) for idx, rec in enumerate(content_recs)}
        
        all_movies = set(collab_dict.keys()) | set(content_dict.keys())
        final_scores = {}
        for mid in all_movies:
            score = 0
            if mid in collab_dict:
                score += self.w_collab * collab_dict[mid]
            if mid in content_dict:
                score += self.w_content * content_dict[mid]
            final_scores[mid] = score
        
        rec_ids = sorted(final_scores, key=final_scores.get, reverse=True)[:top_n]
        return self.collab.movies[self.collab.movies['movie_id'].isin(rec_ids)][['movie_id', 'title']].to_dict('records')

# ==================== INITIALIZE MODELS ====================
ratings, movies = load_movielens()
collab_model = CollaborativeFilter(ratings, movies)
content_model = ContentBasedFilter(movies)
hybrid_model = HybridRecommender(collab_model, content_model)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/movies/all', methods=['GET'])
def get_all_movies():
    # Get only the genre columns (exclude movie_id, title, unknown)
    genre_columns = [col for col in movies.columns if col not in ['movie_id', 'title', 'unknown']]
    
    all_movies = []
    for _, row in movies.iterrows():
        movie_dict = {
            'movie_id': int(row['movie_id']),
            'title': row['title']
        }
        for genre in genre_columns:
            movie_dict[genre] = int(row[genre])
        all_movies.append(movie_dict)
    
    return jsonify({
        "movies": all_movies,
        "genres": genre_columns
    })

@app.route('/recommend/by-preferences', methods=['POST'])
def recommend_by_preferences():
    data = request.json
    preferred_genres = data.get('genres', [])
    liked_movie_ids = data.get('movie_ids', [])
    top_n = data.get('top_n', 12)
    
    genre_columns = [col for col in movies.columns if col not in ['movie_id', 'title']]
    
    preference_vector = np.zeros(len(genre_columns))
    
    for genre in preferred_genres:
        if genre in genre_columns:
            idx = genre_columns.index(genre)
            preference_vector[idx] = 1.0
    
    if liked_movie_ids:
        liked_movies = movies[movies['movie_id'].isin(liked_movie_ids)]
        if not liked_movies.empty:
            liked_genre_vector = liked_movies[genre_columns].mean(axis=0).values
            if preference_vector.sum() > 0:
                preference_vector = (preference_vector * 0.6 + liked_genre_vector * 0.4)
            else:
                preference_vector = liked_genre_vector
    
    if preference_vector.sum() == 0:
        avg_ratings = ratings.groupby('movie_id')['rating'].mean()
        top_movies = avg_ratings.nlargest(top_n).index
        recs = movies[movies['movie_id'].isin(top_movies)][['movie_id', 'title']].to_dict('records')
        for rec in recs:
            rec['movie_id'] = int(rec['movie_id'])
        return jsonify({"recommendations": recs})
    
    movie_vectors = movies[genre_columns].values
    similarities = cosine_similarity([preference_vector], movie_vectors)[0]
    
    movie_scores = list(zip(movies['movie_id'], similarities))
    movie_scores.sort(key=lambda x: x[1], reverse=True)
    
    recommendations = []
    for movie_id, score in movie_scores:
        if movie_id not in liked_movie_ids and len(recommendations) < top_n:
            movie_title = movies[movies['movie_id'] == movie_id]['title'].values[0]
            recommendations.append({
                'movie_id': int(movie_id),
                'title': movie_title,
                'relevance_score': float(score)
            })
    
    return jsonify({"recommendations": recommendations})

@app.route('/recommend/user/<int:user_id>', methods=['GET'])
def recommend_for_user(user_id):
    top_n = request.args.get('top_n', 10, type=int)
    recs = hybrid_model.recommend_for_user(user_id, top_n)
    return jsonify({"user_id": user_id, "recommendations": recs})

@app.route('/recommend/similar/<int:movie_id>', methods=['GET'])
def similar_movies(movie_id):
    top_n = request.args.get('top_n', 10, type=int)
    recs = content_model.recommend_similar_movies(movie_id, top_n)
    return jsonify({"movie_id": movie_id, "similar_movies": recs})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)