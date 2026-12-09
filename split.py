from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_text(text):
  splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 20)
  return splitter.create_documents([text])
  return chunks

if __name__ == "__main__":
  chunks = split_text(load_pdf("/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Study.pdf"))
  print(len(chunks))
  print(chunks[0].page_content)