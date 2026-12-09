import os
from load import load_pdf
from embedding import build_vector_store
from retrieve import retrieve
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from split import split_text

load_dotenv()

llm = ChatOllama(model="qwen2.5:1.5b")

def ask(question, context):
  prompt = (f"Answer from the context.\nContext: {context}\nQuestion: {question}")
  answer = llm.invoke(prompt)
  return answer.content

if __name__ == "__main__":
  text = load_pdf("/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Study.pdf")
  texts = split_text(text)
  store = build_vector_store(texts)
  print("Chat with your pdf: Type 'exit'.")
  while True:
    question = input("Question: ")
    if question.lower() == "exit":
      break
    print(ask(question, retrieve(store, question)))