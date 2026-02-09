from flask import Flask, request, jsonify
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.documents import Document

app = Flask(__name__)

# -----------------------------
# Embeddings
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Sample Hotel Documents
# -----------------------------
docs = [
    Document(page_content="Blossom Inn is a luxury hotel located in Coonoor."),
    Document(page_content="The hotel provides free WiFi and complimentary breakfast."),
    Document(page_content="Facilities include parking, room service, and mountain views."),
    Document(page_content="Check-in is at 12 PM and check-out is at 11 AM.")
]

# -----------------------------
# Qdrant Vector Store
# -----------------------------
vectorstore = QdrantVectorStore.from_documents(
    documents=docs,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="hotel_docs",
)

# -----------------------------
# Ollama LLaMA3
# -----------------------------
llm = Ollama(model="llama3")

# -----------------------------
# API Endpoint
# -----------------------------
@app.route("/chat", methods=["POST"])
def chat():
    user_query = request.json.get("question")

    if not user_query:
        return jsonify({"error": "Question is required"}), 400

    retrieved_docs = vectorstore.similarity_search(user_query, k=3)
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
    Answer the question using only the context below.

    Context:
    {context}

    Question:
    {user_query}

    Give a short and clear answer.
    """

    answer = llm.invoke(prompt)

    return jsonify({
        "question": user_query,
        "answer": answer
    })


if __name__ == "__main__":
    app.run(debug=True)
