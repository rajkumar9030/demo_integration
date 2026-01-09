# =========================
# Imports
# =========================
from flask import Flask, render_template, request
from dotenv import load_dotenv
import os

from pinecone import Pinecone
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

# =========================
# Environment Setup
# =========================
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

INDEX_NAME = "developer-quickstart-py"
TEXT_FIELD = "text"

if not PINECONE_API_KEY or not GOOGLE_API_KEY:
    raise ValueError("Missing API keys")

# =========================
# Pinecone Init
# =========================
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

# =========================
# Embeddings
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5"
)

# =========================
# Vector Store & Retriever
# =========================
vectorstore = PineconeVectorStore.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings,
    text_key=TEXT_FIELD
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# =========================
# Prompt
# =========================
PROMPT = PromptTemplate(
    template="""
Use the following context to answer the question.
If you don't know the answer, say you don't know.

Context:
{context}

Question:
{question}

Helpful answer:
""",
    input_variables=["context", "question"]
)

# =========================
# LLM
# =========================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": PROMPT}
)

# =========================
# Flask App
# =========================
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return "Please enter a question."

    try:
        result = qa.invoke({"query": msg})
        return result["result"]
    except Exception as e:
        print("Error:", e)
        return "⚠️ AI service temporarily unavailable."

# =========================
# Run Server
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
