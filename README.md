
## How to setup on MacOS

1. Extract this ZIP. Open the extracted COM6103 folder in VS Code.
2. A generated chart preview is already available in the folder "output"
3. Open Terminal in VS Code and enter:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```
4. Open analysis.ipynb. Run each code cell in order.

## Questions

- Question 1: How do recorded prices differ between standard and turbocharged vehicles?​
- Question 2: How accurately can engine size be used to predict recorded vehicle prices?​

## Files

| File | Purpose 
| analysis.py | Python code|
| data/ | Unchanged original data/dictionary and source/licence |
| output/ | Three generated graphs, cleaned data, summary statistics, test predictions and run log |
