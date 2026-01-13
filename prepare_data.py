import pandas as pd
import ast

# Load TMDB dataset
df = pd.read_csv("data/tmdb_5000_movies.csv")

# Keep only required columns
df = df[["title", "genres", "overview", "vote_average"]]

# Drop rows with missing overview
df = df.dropna(subset=["title", "genres", "overview", "vote_average"])

df["overview"] = df["overview"].astype(str)
df["genres"] = df["genres"].astype(str)
df["title"] = df["title"].astype(str)

df = df.sort_values("vote_average", ascending=False).head(2500)

# Convert genres from JSON-like string to readable text


def parse_genres(genres_str):
    genres = ast.literal_eval(genres_str)
    return ", ".join([g["name"] for g in genres])


df["genre"] = df["genres"].apply(parse_genres)

# Rename columns
df.rename(columns={"vote_average": "rating"}, inplace=True)

# Select final columns
final_df = df[["title", "genre", "overview", "rating"]]

# Save clean dataset
final_df.to_csv("data/movies.csv", index=False)

print("✅ movies.csv created successfully")
