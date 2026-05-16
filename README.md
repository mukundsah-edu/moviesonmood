# Movie Recommender

![Movie Recommender Screenshot](screenshot.png)

This is a movie recommendation system built with Flask, pandas, numpy, and scikit-learn.
It features a hybrid recommendation approach combining collaborative filtering and content-based filtering.

## Features

- **Genre Selection**: Users can select their preferred genres.
- **Movie Search**: Users can search for and select movies they love.
- **Hybrid Recommendations**: Provides personalized movie recommendations based on selected genres and liked movies.
- **User ID Recommendations**: (Advanced) Get recommendations for a specific user ID.
- **Similar Movies**: (Advanced) Find movies similar to a given movie ID based on content.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <YOUR_GITHUB_REPOSITORY_URL>
    cd MovieOnMood
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the application**:
    ```bash
    python app.py
    ```

    The application will run on `http://127.0.0.1:5001/`.

## Data

The application uses the MovieLens 100k dataset. If the `data/ml-100k` directory is not found, the application will automatically download and extract it upon startup.
