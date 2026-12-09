from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from langchain_core.vectorstores import InMemoryVectorStore 
from load import load_pdf
from split import split_text
from langchain_ollama import OllamaEmbeddings

load_dotenv()

def build_vector_store(chunks):
  embeddings = OllamaEmbeddings(model = "nomic-embed-text")
  vector_store = InMemoryVectorStore.from_texts(
    texts = [chunk.page_content for chunk in chunks],
    embedding=embeddings,
    )
  return vector_store

if __name__ == "__main__":
  chunks = split_text(load_pdf("/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Study.pdf"))
  store = build_vector_store(chunks)
  print(store)


    # embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")
