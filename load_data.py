import pandas as pd
import os
import zipfile
import requests
from io import BytesIO

def load_movielens():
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
    movies = pd.read_csv(
        "data/ml-100k/u.item", sep='|', encoding='latin-1', header=None,
        usecols=[0, 1, 4], names=['movie_id', 'title', 'genres']
    )
    # Convert genres to binary columns (for content-based)
    movies['genres'] = movies['genres'].str.split('|')
    genre_dummies = movies['genres'].str.join('|').str.get_dummies('|')
    movies = pd.concat([movies.drop('genres', axis=1), genre_dummies], axis=1)
    
    return ratings, movies

if __name__ == "__main__":
    ratings, movies = load_movielens()
    print(f"Loaded {len(ratings)} ratings, {len(movies)} movies")