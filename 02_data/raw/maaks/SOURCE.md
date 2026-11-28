# MA'AKS raw files

- Source: https://github.com/sabudalfa/ArabicTextSentimentSwap (branch `main`), downloaded 2026-11-25 by Claude.
- Paper: Mughaus et al., "MA'AKS: manually-curated parallel dataset for Arabic text sentiment swap", Language Resources and Evaluation 60(1), 2026, doi:10.1007/s10579-025-09895-4.
- Licence: none stated in the repository (checked 2026-11-25). Do not redistribute the texts until the authors confirm; cite the paper.
- File: `SentimentSwapFinal.xlsx`, sheet `SentimentSwapFinal` (the second sheet is empty). 5,000 rows, columns `polarity, source, target, rule, split`.
  - `polarity`: polarity of `source` (1 positive, -1 negative); `target` has the opposite polarity.
  - `rule`: edit-rule code (digits combine rules, e.g. 12 = rules 1 and 2).
  - `split`: train 3,600 / validation 400 / test 1,000.
- SHA-256: see `02_data/manifests/raw_files.csv`.
- Processing: notebook `03_code/notebooks/01_prepare_data.ipynb`. Five rows are excluded (`02_data/audits/exclusions.csv`), giving 3,596 / 399 / 1,000 pairs, the counts in the plan.
