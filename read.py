import numpy as np
import pandas as pd


def read_ratings(filename: str):
    df = pd.read_csv(filename)
    return df, df.pivot(index='userId', columns='movieId', values='rating')


def read_movies(filename: str):
    return pd.read_csv(filename).set_index('movieId')


def cut(ratings_matrix, min_user, min_movie):
    ratings_matrix = ratings_matrix.dropna(thresh=min_user, axis=0)
    return ratings_matrix.dropna(thresh=min_movie, axis=1)


def demean(ratings_matrix, fill=2.5):
    R = ratings_matrix.fillna(fill).values
    user_ratings_mean = np.mean(R, axis=1)
    return R - user_ratings_mean.reshape(-1, 1), user_ratings_mean
