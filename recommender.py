import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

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
        
        scores = {}
        for movie in rated_movies:
            sim_scores = self.item_sim_df[movie]
            rating = user_ratings[movie]
            for other_movie in sim_scores.index:
                if other_movie not in rated_movies:
                    scores[other_movie] = scores.get(other_movie, 0) + sim_scores[other_movie] * rating
        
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