import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import pipeline

embedder = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("embeddings/movies.faiss")

with open("embeddings/docs.pkl", "rb") as f:
    docs = pickle.load(f)

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    max_length=256
)


def recommend_movie(query, k=3):
    query_emb = embedder.encode([query])
    _, indices = index.search(query_emb, k)

    retrieved_movies = [docs[i] for i in indices[0]]

    titles = [movie["title"] for movie in retrieved_movies]

    context = "\n\n".join(
        f"Title: {m['title']}\nGenre: {m['genre']}\nRating: {m['rating']}\nOverview: {m['overview']}"
        for m in retrieved_movies
    )

    prompt = f"""
You are a movie recommendation assistant.

ONLY recommend movies from the list below.
Do not invent new movies.

Movies:
{', '.join(titles)}

Context:
{context}

User query:
{query}

Recommend the best 2–3 movies with short reasons.
"""

    response = llm(prompt)[0]["generated_text"]

    return response, retrieved_movies
