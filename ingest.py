import pandas as pd
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load cleaned dataset
df = pd.read_csv("data/movies.csv")

# Extra safety
df = df.dropna()
df = df.astype(str)

documents = []
texts = []

for _, row in df.iterrows():
    doc = {
        "title": row["title"],
        "genre": row["genre"],
        "rating": float(row["rating"]),
        "overview": row["overview"]
    }
    documents.append(doc)
    texts.append(f"{doc['title']} {doc['genre']} {doc['overview']}")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Encode safely
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save artifacts
faiss.write_index(index, "embeddings/movies.faiss")
with open("embeddings/docs.pkl", "wb") as f:
    pickle.dump(documents, f)

print("✅ FAISS index created successfully")
