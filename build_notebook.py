"""Convert hw5_regression.py (# %% cells) into hw5_regression.ipynb; execute with
   jupyter nbconvert --to notebook --execute --inplace hw5_regression.ipynb"""
import re
from pathlib import Path

import nbformat

src = Path(__file__).with_name("hw5_regression.py").read_text()
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    if block.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in block.split("\n")[1:])
        cells.append(nbformat.v4.new_markdown_cell(body.strip()))
    else:
        cells.append(nbformat.v4.new_code_cell(block.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, Path(__file__).with_name("hw5_regression.ipynb"))
