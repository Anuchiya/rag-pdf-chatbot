import os
import faiss
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# -------------------------------
# STEP 1: Load PDFs
# -------------------------------
documents = []
data_folder = "data"

for file in os.listdir(data_folder):
    if file.endswith(".pdf"):
        pdf_path = os.path.join(data_folder, file)
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())

print(f"✅ Loaded {len(documents)} pages from PDFs")

# -------------------------------
# STEP 2: Split text into chunks
# -------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)
print(f"✅ Split into {len(chunks)} text chunks")

# -------------------------------
# STEP 3: Create embeddings
# -------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [chunk.page_content for chunk in chunks]
embeddings = embedding_model.encode(texts)

print("✅ Embeddings created successfully")

# -------------------------------
# STEP 4: Store embeddings in FAISS
# -------------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("✅ FAISS index created")

# -------------------------------
# STEP 5: Query & retrieve answers
# -------------------------------
while True:
    query = input("\n❓ Ask a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("👋 Exiting RAG system")
        break

    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(query_embedding, k=3)

    print("\n🔍 Relevant content from PDFs:\n")

    for i in indices[0]:
        print(texts[i][:500])
        print("-" * 70)
