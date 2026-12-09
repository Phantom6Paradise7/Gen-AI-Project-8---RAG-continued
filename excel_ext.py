import pandas as pd

path = "/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 2/Sample.pdf/Online_Food_Delivery_Industry_Study.xlsx"
df = pd.read_excel(path)
print(df)

print(dir(pd))

sheets = pd.read_excel(path, sheet_name=None)

print(sheets.keys())