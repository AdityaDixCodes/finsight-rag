import sys
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  # reads .env into environment variables; Gemini looks for GOOGLE_API_KEY

# ---------- RETRIEVE (same as search.py) ----------
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 3})

question = sys.argv[1]
docs = retriever.invoke(question)
print("Retrieved pages:", [d.metadata["page"] + 1 for d in docs])

# ---------- AUGMENT: build the context block ----------
# Label each chunk with its page so the LLM can cite it.
context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d in docs)

# ---------- PROMPT: the guardrails live here ----------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial analyst assistant. Answer ONLY using the context below. "
     "If the context does not contain the answer, reply exactly: "
     "\"I don't know based on the provided documents.\" "
     "Cite the page for each fact, like (p. 4).\n\nContext:\n{context}"),
    ("human", "{question}"),
])

# ---------- GENERATE ----------
# temperature=0 -> most deterministic output; we want facts, not creativity.
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# LangChain "LCEL" chain: prompt -> model -> plain string. The | pipes output to input.
chain = prompt | llm | StrOutputParser()
print("\nANSWER:\n" + chain.invoke({"context": context, "question": question}))