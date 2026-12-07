# Finding what the chatbot cannot answer

Code, raw results and manuscript for *Finding What the Chatbot Cannot Answer: Conformal Fallback Calibration for Knowledge-Gap Discovery in Intent-Based Assistants* (Teeraphat Inta, Silpakorn University).

A controlled study of knowledge-gap discovery: hide some intents from an intent-based assistant, calibrate a conformal fallback threshold on covered queries, cluster the rejected pool, and measure how many hidden intents are recovered.

## Layout
- `code/exp.py` main experiment on Banking77
- `code/exp2.py` score and clusterer ablations, gap-volume law, CLINC150 with out-of-scope noise
- `code/exp3.py` HWU64 replication (`H`), assistant quality (`Q`), per-gap detectability (`P`), noise filters (`N`), gap-volume cap on HWU64 (`S`); run as `python exp3.py <part>`
- `code/cal.py` calibration validity check on CLINC150
- `code/analyze.py`, `code/analyze3.py`, `code/fig2.py` summaries, bootstrap intervals and figures
- `code/kaggle_exp.py` embedding and language-model labelling stage; written but never run, and not evaluated in the paper
- `results/` raw per-run CSV files
- `paper/` LaTeX source, figures and PDF

## Data
Not redistributed; scripts expect local copies in the script directory.
- Banking77: PolyAI task-specific-datasets (CC BY 4.0)
- CLINC150: `data_full.json` saved as `clinc.json` (CC BY 3.0)
- HWU64: xliuhw/NLU-Evaluation-Data (CC BY 4.0)

Python 3 with numpy, pandas, scikit-learn (HDBSCAN needs scikit-learn 1.3 or later), scipy, matplotlib. CPU only.

## Licence
Code: MIT. Manuscript text and figures: all rights reserved by the author until publication.
