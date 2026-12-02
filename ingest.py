from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---------- EXTRACT ----------
# PyPDFLoader reads the PDF and returns a list of LangChain "Document" objects,
# one per page. Each Document has .page_content (the text) and .metadata
# (source file + page number). Keeping metadata lets us cite where an answer came from.
docs = PyPDFLoader("northwind_q3_report.pdf").load()
print(f"Loaded {len(docs)} pages")

# ---------- TRANSFORM 1: CHUNK ----------
# Pages are too big and mix topics, so we split into ~500-character chunks.
# "Recursive" = try splitting on paragraphs first, then lines, then sentences,
# then words, so we cut at natural boundaries instead of mid-sentence.
# chunk_overlap=50 repeats the last 50 chars of one chunk at the start of the
# next, so a fact sitting on a boundary isn't lost.
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")
print("Sample chunk:", chunks[0].page_content[:200], chunks[0].metadata)

# ---------- TRANSFORM 2: EMBED ----------
# An embedding model turns text into a vector (list of numbers) where similar
# MEANINGS end up close together. all-MiniLM-L6-v2 is free, runs locally,
# needs no API key, and outputs 384 numbers per chunk.
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embedding dimensions:", len(emb.embed_query("revenue growth")))

# ---------- LOAD ----------
# FAISS embeds every chunk and stores the vectors in an index built for fast
# nearest-neighbor search. save_local writes it to disk so we only pay the
# embedding cost once; search.py just loads it.
db = FAISS.from_documents(chunks, emb)
db.save_local("faiss_index")
print("Saved index to faiss_index/")