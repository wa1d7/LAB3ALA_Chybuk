import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from read import demean


def predict(ratings_matrix, k, fill=2.5):
    R_demeaned, user_ratings_mean = demean(ratings_matrix, fill)
    U, sigma, Vt = svds(R_demeaned, k=k)
    all_user_predicted_ratings = np.dot(np.dot(U, np.diag(sigma)), Vt) + user_ratings_mean.reshape(-1, 1)
    return pd.DataFrame(all_user_predicted_ratings,
                        columns=ratings_matrix.columns, index=ratings_matrix.index)


def recommend(user_id, preds_df, ratings_matrix, movies, n=10):
    not_seen = ratings_matrix.loc[user_id].isna()
    ids = preds_df.loc[user_id][not_seen].nlargest(n).index
    return movies.loc[ids, ['title', 'genres']]
