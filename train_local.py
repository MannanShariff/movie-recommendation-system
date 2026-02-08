import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Load raw data
df = pd.read_csv("movies_metadata.csv")

# Example preprocessing (match what you did in Colab)
df["overview"] = df["overview"].fillna("")

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["overview"])

# Indices
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

# Save pickles (LOCAL ENV)
df.to_pickle("df.pkl")
pickle.dump(tfidf, open("tfidf.pkl", "wb"))
pickle.dump(tfidf_matrix, open("tfidf_matrix.pkl", "wb"))
pickle.dump(indices, open("indices.pkl", "wb"))

print("Pickles rebuilt locally ✅")
