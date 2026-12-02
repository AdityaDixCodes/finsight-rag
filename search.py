import sys
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Same model as ingest.py. Different models = incompatible vector spaces.
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load from disk instead of re-embedding. Pickle can run code on load,
# so only load indexes you built yourself.
db = FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)

# sys.argv[1] = the question typed after the script name.
# Returns the k=3 nearest chunks and a score for each.
for doc, score in db.similarity_search_with_score(sys.argv[1], k=3):
    print(f"[{score:.3f}] page {doc.metadata['page'] + 1}: {doc.page_content[:120]}...\n")