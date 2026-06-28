"""
Chapter 20 - Retrieval-Augmented Generation (RAG)
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

RAG = give an LLM access to your own documents.
It reads your documents, finds the relevant parts, then answers.
This stops the model from making things up (hallucinating).

Requirements: pip install langchain langchain-community faiss-cpu sentence-transformers
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# 1. Load your document
# Replace this with any .txt file you want to chat with
sample_document = """
Remote Work Policy
Employees may work remotely up to 3 days per week.
Remote work must be approved by your direct manager.
All remote employees must be available during core hours: 10am to 3pm.
Equipment: The company provides a laptop. Internet costs are not reimbursed.
Security: Always use the company VPN when working remotely.

Vacation Policy
All full-time employees receive 15 days of paid vacation per year.
Vacation days must be requested at least 2 weeks in advance.
Unused vacation days can be carried over (maximum 5 days).
"""

with open("company_handbook.txt", "w") as f:
    f.write(sample_document)

# 2. Split the document into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks   = splitter.create_documents([sample_document])
print(f"Split document into {len(chunks)} chunks")

# 3. Turn chunks into vectors and store in FAISS
# This uses a free local model (no API key needed)
embeddings  = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vectors stored in FAISS")

# 4. Set up retrieval
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Test retrieval directly
question = "What is the remote work policy?"
relevant_chunks = retriever.get_relevant_documents(question)
print(f"\nQuestion: {question}")
print(f"\nMost relevant chunks:")
for i, chunk in enumerate(relevant_chunks):
    print(f"\nChunk {i+1}:")
    print(chunk.page_content)

# 5. For full Q&A you need an LLM (OpenAI, Anthropic, or a local model)
# Uncomment and fill in your key to use OpenAI:
#
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model="gpt-3.5-turbo", openai_api_key="your-key")
# qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever,
#                                        return_source_documents=True)
# result = qa_chain(question)
# print("\nAnswer:", result['result'])
