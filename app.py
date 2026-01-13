import streamlit as st
from rag_pipeline import recommend_movie

st.set_page_config(page_title="AI Movie Recommender", layout="centered")

st.title("🎬 AI Movie Recommendation Chatbot")
st.write("Ask for movie recommendations using natural language.")

query = st.text_input("What kind of movie do you want?")

if query:
    with st.spinner("Generating recommendations..."):
        response, retrieved_titles = recommend_movie(query)

    st.subheader("🤖 Recommended Movies")

response, movies = recommend_movie(query)

for movie in movies:
    st.markdown(f"### 🎬 {movie['title']}")
    st.markdown(f"**⭐ Rating:** {movie['rating']}")
    st.markdown(f"**🎭 Genre:** {movie['genre']}")
    st.markdown(f"**📝 Overview:** {movie['overview'][:200]}...")
    st.markdown("---")

with st.expander("🔍 Retrieved Movies (RAG Transparency)"):
    for movie in movies:
        st.write(f"- {movie['title']}")
