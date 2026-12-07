# Finding what the chatbot cannot answer

Code and raw results for *Finding What the Chatbot Cannot Answer: Conformal Fallback Calibration for Knowledge-Gap Discovery in Intent-Based Assistants* (Teeraphat Inta, Silpakorn University; contact teerapat2543jame@gmail.com).

A controlled study of **knowledge-gap discovery**. Hide some intents from an intent-based assistant, calibrate a conformal fallback threshold on covered queries so that at most a share alpha of answerable questions is rejected, cluster the rejected pool, and measure how many hidden intents are recovered. Everything runs on CPU in minutes, on public data, with fixed seeds.

![Gap recall by number of hidden intents and by false-fallback budget](figs/fig1_recall_vs_g_alpha.png)

## Results at a glance

| Question | Answer (mean, 95% bootstrap CI) |
|---|---|
| Banking77, 10 hidden intents, alpha = 0.10: how many hidden intents does the method recover? | **77.5%** (72.5 to 82.5), against 15.5% for a random pool and 45.0% for clustering the whole log |
| Is the rejection budget respected? | Yes when calibrated on deployment-like data (9.2 to 9.8% of covered queries rejected for a 10% target). On CLINC150 with training-data calibration it was exceeded (15.4%) and returned to 9.6% with a validation split |
| How many queries does a gap need before it can be found? | Recall 6, 12, 26, 56, 75% at 3, 5, 10, 20, 40 queries per gap |
| Does the choice of uncertainty score matter? | No: paired differences within 3.3 points, intervals include zero |
| What do real out-of-scope queries in the log do? | Recall falls from 57% to 35% and 29% at 10% and 20% contamination |
| Does it replicate on HWU64? | **Not against a random pool** (55.8% against 60.0%, paired difference -4.2 points, CI -12.5 to +4.2): hidden intents are 49% of that stream, so a random sample already contains them. With gap volume capped at 25, 50, 100 queries the advantage returns (+40, +33, +32 points) |
| Does a better assistant help? | Yes: recall 53.6% to 86.7% as its training data grow from 10% to 100% |
| Can noise be filtered? | A density filter that keeps the densest 60% of the pool recovers about 20 points at every noise level; a far-from-covered-data filter does not help and hurts under noise |
| Can we predict which gaps are found? | A logistic model on four pool statistics: cross-validated AUC 0.84 |

## Figures

![Depth, noise and budget](figs/fig2_depth_noise_budget.png)
*Gap recall against queries per gap (left), recall with real out-of-scope queries mixed in (centre), share of covered queries rejected against the 0.10 target (right).*

![HWU64 replication](figs/fig4_hwu64_replication.png)
*HWU64: the method does not beat a random pool when hidden intents dominate the stream (left); the advantage returns when their volume is capped (right).*

![Assistant quality](figs/fig3_assistant_quality.png)
*A better assistant finds more gaps.*

![Noise filters](figs/fig5_noise_filters.png)
*Density filtering helps under noise; far-from-data filtering does not.*

![Per-gap detectability](figs/fig6_per_gap_detectability.png)
*What makes an individual gap findable: volume in the pool, distance from covered intents, cluster coherence.*

## Tables

### Banking77 main experiment (20 gap sets per row)
|   hidden |   alpha | method              | recall            |   cluster_precision |   contamination |
|---------:|--------:|:--------------------|:------------------|--------------------:|----------------:|
|        5 |    0.05 | fallback+cluster    | 57.0 [46.0, 68.0] |                33.2 |            63.4 |
|        5 |    0.05 | random-pool+cluster | 15.4 [9.2, 21.5]  |                 1.9 |            93.8 |
|        5 |    0.1  | fallback+cluster    | 65.0 [58.0, 72.0] |                25.5 |            70.4 |
|        5 |    0.1  | random-pool+cluster | 16.0 [10.0, 23.0] |                 2   |            93.2 |
|        5 |    0.2  | fallback+cluster    | 76.0 [69.0, 83.0] |                19.8 |            78.2 |
|        5 |    0.2  | random-pool+cluster | 15.0 [7.0, 23.0]  |                 1.9 |            93.6 |
|       10 |    0.05 | fallback+cluster    | 58.0 [51.0, 64.0] |                48.2 |            44.5 |
|       10 |    0.05 | random-pool+cluster | 20.5 [16.0, 25.5] |                 5.4 |            87.2 |
|       10 |    0.1  | fallback+cluster    | 77.5 [72.0, 82.5] |                42.3 |            52.6 |
|       10 |    0.1  | random-pool+cluster | 15.5 [11.0, 20.0] |                 4   |            86.9 |
|       10 |    0.2  | fallback+cluster    | 80.0 [75.0, 85.0] |                33.7 |            62.4 |
|       10 |    0.2  | random-pool+cluster | 20.0 [15.5, 25.0] |                 5   |            87.2 |
|       20 |    0.05 | fallback+cluster    | 64.0 [59.7, 68.2] |                62.7 |            24.2 |
|       20 |    0.05 | random-pool+cluster | 19.8 [16.6, 23.1] |                10.3 |            73.8 |
|       20 |    0.1  | fallback+cluster    | 69.5 [65.0, 74.0] |                54.7 |            31.1 |
|       20 |    0.1  | random-pool+cluster | 16.5 [13.5, 19.7] |                 8.6 |            74   |
|       20 |    0.2  | fallback+cluster    | 72.0 [69.0, 75.0] |                49.9 |            40.7 |
|       20 |    0.2  | random-pool+cluster | 15.0 [12.0, 17.8] |                 7.5 |            73.8 |

### Assistant quality (Banking77, 10 hidden intents)
|   frac |   train_n |   covered_acc | recall            |   random_pool |
|-------:|----------:|--------------:|:------------------|--------------:|
|   0.1  |   698.167 |          66.6 | 53.6 [44.2, 62.5] |          10   |
|   0.25 |  1745.58  |          81.9 | 58.0 [50.5, 65.9] |          14.2 |
|   0.5  |  3491.25  |          87.9 | 73.1 [67.2, 79.2] |          15.8 |
|   1    |  6982.25  |          91.3 | 86.7 [80.8, 91.7] |          12.5 |

### Noise filters, gap recall in % (CLINC150 with out-of-scope noise)
|   noise | baseline          | density-filter    | far+density       | far-filter        |
|--------:|:------------------|:------------------|:------------------|:------------------|
|     0   | 56.7 [51.1, 62.8] | 78.1 [72.8, 83.9] | 73.3 [68.1, 78.9] | 56.1 [49.4, 63.3] |
|     0.1 | 41.7 [35.0, 48.3] | 59.9 [52.8, 67.0] | 54.0 [47.7, 60.6] | 35.6 [28.9, 42.8] |
|     0.2 | 32.2 [25.6, 38.3] | 52.3 [45.8, 59.7] | 46.8 [41.0, 53.7] | 21.1 [13.9, 29.4] |

## Reproduce

```bash
pip install numpy pandas scikit-learn scipy matplotlib   # scikit-learn >= 1.3 for HDBSCAN
# put the datasets next to the scripts (see Data), then
python code/exp.py            # Banking77 main experiment    -> results/results.csv
python code/exp2.py           # ablations, CLINC150 noise     -> results/results2.csv
python code/exp3.py H         # HWU64 replication; also Q, P, N, S
python code/analyze.py && python code/analyze3.py && python code/fig2.py
```

## Layout
- `code/exp.py` main experiment on Banking77
- `code/exp2.py` score and clusterer ablations, gap-volume law, CLINC150 with out-of-scope noise
- `code/exp3.py` HWU64 replication (`H`), assistant quality (`Q`), per-gap detectability (`P`), noise filters (`N`), gap-volume cap on HWU64 (`S`)
- `code/cal.py` calibration validity check on CLINC150
- `code/analyze.py`, `code/analyze3.py`, `code/fig2.py` summaries, bootstrap intervals and figures
- `code/kaggle_exp.py` embedding and language-model labelling stage; written but never run, not evaluated in the paper
- `results/` raw per-run CSV files behind every number above
- `paper/` withheld while the manuscript is under double-anonymized review; it will be added after the review
- `figs/` figures shown in this README

## Data
Not redistributed; scripts expect local copies in the script directory.
- Banking77: PolyAI task-specific-datasets (CC BY 4.0)
- CLINC150: `data_full.json` saved as `clinc.json` (CC BY 3.0)
- HWU64: xliuhw/NLU-Evaluation-Data (CC BY 4.0)

## Limitations
Classical text features and a linear assistant only; the embedding and language-model labelling stage is specified but not evaluated. Gap-set sizes are small (20 sets on Banking77, 15 on HWU64), so intervals are wide. Assistance by an AI system in preparing code and text is declared in the manuscript.

## Licence
Code: MIT. Figures and manuscript text: all rights reserved by the author until publication.
