from pypdf import PdfReader

def load_pdf(path):
  reader = PdfReader(path)
  text = ""
  for page in reader.pages:
    text += page.extract_text()
  return text 

if __name__ == "__main__":
  text = load_pdf("/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Study.pdf")
  print(text[0:300])