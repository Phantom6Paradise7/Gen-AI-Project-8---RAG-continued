from load import load_pdf
from split import split_text
from embedding import build_vector_store

def retrieve(store, question, k = 3):
  results = store.similarity_search(question, k = k)
  context = ""
  for r in results:
    context += r.page_content + "\n\n"
  return context
  # return results

if __name__ == "__main__":
  store = build_vector_store(split_text(load_pdf("/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Study.pdf")))
  question = input("Question: ")
  print(retrieve(store, question))