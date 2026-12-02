# Homework 5 — Two-sample tests, proportions, and simple linear regression

Xinchen Leng

| File | Contents |
|---|---|
| `report.pdf` | Full write-up: Part 1 analytical solutions and Part 2 answers with figures |
| `hw5_regression.ipynb` | Part 2 coding problem, executed notebook with all output and plots |
| `hw5_regression.py` | Same code as a plain script (the notebook is built from it) |
| `output.txt` | Console output of the script |
| `part1_check.py` | Numerical check of every Part 1 answer |
| `figures/` | All plots (PDF and PNG) |

## Reproduce

```bash
pip install numpy pandas matplotlib statsmodels scipy nbformat nbconvert
python hw5_regression.py          # prints results, writes figures/, results.json, macros.tex
python part1_check.py             # Part 1 arithmetic
python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace hw5_regression.ipynb
tectonic report.tex               # rebuild the PDF (optional)
```

Data are simulated exactly as specified in the assignment (`np.random.seed(42)`, n = 420).
