from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Qdrant
from langchain.chains import ConversationalRetrievalChain
from qdrant_client import QdrantClient

# Step 1: Load knowledge
loader = TextLoader("data/knowledge.txt")
documents = loader.load()

# Step 2: Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)
docs = text_splitter.split_documents(documents)

# Step 3: Qdrant client
client = QdrantClient(url="http://localhost:6333")

# Step 4: Embeddings
embeddings = OpenAIEmbeddings()

# Step 5: Store embeddings in Qdrant
vectorstore = Qdrant.from_documents(
    docs,
    embeddings,
    url="http://localhost:6333",
    collection_name="chatbot_collection"
)

# Step 6: LLM
llm = ChatOpenAI(temperature=0)

# Step 7: Conversational RAG chain
chat_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever()
)

# Step 8: Chat loop
chat_history = []

print("🤖 Qdrant RAG Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    response = chat_chain.run({
        "question": user_input,
        "chat_history": chat_history
    })

    print("Bot:", response)

    chat_history.append((user_input, response))
