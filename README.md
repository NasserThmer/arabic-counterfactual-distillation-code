# Arabic Counterfactual Distillation: Code

Reproducibility materials for **Pairwise Counterfactual Supervision and Knowledge Distillation for Arabic Sentiment Classification under Dialect Shift**.

The paper studies whether a compact Arabic sentiment classifier benefits from learning the relative polarity of counterfactual text pairs. The factorial experiment separates the effects of ranking and knowledge distillation. An exploratory follow-up compares two ways to correct the teacher's targets before distillation.

## Key findings

- At the smallest training budget, adding pairwise ranking changed dialect Macro-F1 by **+0.55 points** without distillation and **+0.05 points** with distillation. The adjusted intervals included zero and crossed the relevant practical thresholds.
- Without distillation, original partners exceeded shuffled partners by **+2.67 points in Both-correct** in an exploratory comparison. The incremental benefit over plain fine-tuning remained uncertain.
- In the matched teacher-correction follow-up, pairwise minus individual correction was **−0.67 points in Both-correct** on reused dialect pairs, with a descriptive 95% interval of **[−2.24, +0.58]**.

## Experimental flow

~~~mermaid
flowchart TD
    A["MA’AKS MSA training pairs"] --> B["Shared splits, budgets and seeds"]
    B --> C["Factorial training and shuffled controls"]
    B --> D["Matched teacher-score correction"]
    C --> E["Held-out MSA and dialect evaluation"]
    D --> F["MSA margin selection and exploratory dialect reuse"]
    E --> G["Per-seed predictions and effect estimates"]
    F --> G
~~~

| Component | Design |
|---|---|
| Training data | Complementary-polarity pairs from MA’AKS MSA. The nominal budgets are 384, 899 and 3,596 pairs. The first contains 385 pairs after cluster-preserving selection. |
| Model | MARBERTv2 teacher and a six-layer student initialized from teacher layers 0, 2, 4, 6, 8 and 11 of the pinned base checkpoint. |
| Factorial arms | A uses cross-entropy, B adds pair ranking, C adds knowledge distillation, and D adds both. Shuffled-partner controls at the lowest budget retain the ranking objective and change the partner assignment. |
| Correction arms | Individual and pairwise correction share the margin, eligible pairs and distillation mask. The margin grid is 0.5, 1 and 2. MSA development selects margin 1. |
| Evaluation | The factorial study's primary dialect Macro-F1 contrasts use paired bootstrap intervals over seeds and test clusters. Both-correct measures the percentage of pairs with both texts classified correctly. The follow-up dialect evaluation reuses the factorial dialect set and is exploratory. |


## Objectives

For binary logits, the polarity score is $s(x)=z_+(x)-z_-(x)$. With source label $y_i$, source $x_i$, counterfactual target $x'_i$, and target assignment $\pi(i)$, the ranking loss is

$$
L_{\mathrm{pair}}=\frac{1}{N}\sum_i
\mathrm{softplus}\!\left(m-(2y_i-1)[s(x_i)-s(x'_{\pi(i)})]\right).
$$

The identity assignment is used for original pairs. The shuffled control changes $\pi$ in this term. The distillation loss averages the teacher-to-student divergence over both sides:

$$
L_{\mathrm{KD}}=\frac{T^2}{2N}\sum_{j=1}^{2N}
D_{\mathrm{KL}}\!\left(\mathrm{softmax}(z_j^t/T)\,\Vert\,\mathrm{softmax}(z_j^s/T)\right).
$$

Arm D minimizes $L_{\mathrm{CE}}+\lambda L_{\mathrm{pair}}+\beta L_{\mathrm{KD}}$, with cross-entropy averaged over the two sides. The factorial runs use $m=1$, $T=2$, $\beta=0.75$ and the frozen ranking weight $\lambda=0.10$ for the ranking arms. See [losses.py](03_code/acd/losses.py).

For teacher-score correction, let $p$ and $n$ denote the scores for the gold-positive and gold-negative texts. A common shift is feasible when $p-n\ge 2m$. The smallest absolute shared shift is

$$
\delta=\mathrm{clip}(0,\,m-p,\,-m-n),
\qquad(p',n')_{\rm pair}=(p+\delta,n+\delta).
$$

The individual comparator uses $(p',n')_{\rm ind}=(\max(p,m),\min(n,-m))$. Both correction arms omit the KD term for infeasible pairs and keep cross-entropy. See [study2_objectives.py](09_pairwise_correction/code/study2_objectives.py).

### Worked example

With teacher scores $p=0.5$ and $n=-2.0$ and a margin of $m=1$, individual correction gives $(1.0,-2.0)$. The smallest feasible shared shift is $+0.5$, giving $(1.0,-1.5)$. Both outputs meet the margin. The shared shift preserves the original score gap of $2.5$.

## Run the experiments

Clone the code repository:

~~~sh
git clone https://github.com/NasserThmer/arabic-counterfactual-distillation-code.git
cd arabic-counterfactual-distillation-code
python -m pip install -r 03_code/requirements.txt
~~~

For Colab, place the repository in Google Drive under the folder name
`arabic-counterfactual-distillation-code`, open the notebooks from that
copy, and select a GPU runtime for model training.

Obtain the two source spreadsheets under their original terms and place
them at the following paths. Check their SHA-256 digests against the
[raw-file manifest](02_data/manifests/raw_files.csv) before preparation.

| Input | Location |
|---|---|
| [MA'AKS](02_data/raw/maaks/SOURCE.md) | `02_data/raw/maaks/SentimentSwapFinal.xlsx` |
| [DialectSentEval Subtask 2 development data](02_data/raw/dialect/SOURCE.md) | `02_data/raw/dialect/SentimentSwapSharedTaskVal.xlsx` |

### Notebook order and outputs

| Step | Notebook | Input and output |
|---|---|---|
| 1. Prepare data | [01](03_code/notebooks/01_prepare_data.ipynb) | Reads the source spreadsheets and generates `02_data/processed/pairs.csv` and budget files. |
| 2. Run development experiments | [02](03_code/notebooks/02_development.ipynb) | Uses the prepared pairs to train the development arms and select the ranking weight and projection variant. |
| 3. Freeze the run configuration | [03](03_code/notebooks/03_freeze_protocol.ipynb) | Writes the factorial protocol from the development decisions. Keep the regenerated freeze with the new run. |
| 4. Run final factorial experiments | [04](03_code/notebooks/04_final_runs.ipynb) | Uses the frozen configuration and writes per-run predictions and environment records under `04_outputs/final/`. |
| 5. Analyse factorial results | [05](03_code/notebooks/05_analysis.ipynb) | Reads the prepared data and run outputs, and produces summary tables and bootstrap contrasts. |
| 6. Run correction follow-up | [06–10](03_code/notebooks/) | Checks the inputs, analyses teacher scores, verifies the objective, selects the margin on MSA development data and runs the exploratory dialect comparison. |

Start with notebook 01 on a fresh copy. If using notebook 00 for a
setup check, run it after data preparation because it expects the
processed pairs. Use a working copy for reruns because analysis and
training may write to local output folders.

### Reproducibility scope

This public release includes the experiment code, notebooks, settings,
and data-source documentation. Historical split identifiers, archived
predictions, teacher caches, and follow-up decision records are held in
the restricted archive. Some follow-up notebooks check historical input
fingerprints and require those records. The original point estimates
can be checked against the archived predictions with access to that
archive. End-to-end GPU training and interval regeneration from a
clean public clone have yet to be verified.

### Study 1 development sensitivity analysis

The [development contrast table](05_analysis/contrast_intervals_development.csv)
contains the exploratory MSA development results. For the seed-43 analysis,
use the row with `contrast=D-C`, `metric=macro_f1`, `split=dev`, and
`budget=384` (385 retained training pairs). The `per_seed` field lists the
paired differences in seed order 42–46. The mean was +1.51 Macro-F1 points
across all five seeds and approximately +0.33 points after omitting seed 43
from both arms in a post hoc sensitivity analysis.

The archived prediction verifier recomputes eight manuscript point
estimates from archived predictions. The development sensitivity analysis
is documented in the linked table and falls outside the verifier's scope.

## License

The original project code and associated software documentation are
released under the [MIT License](LICENSE). The grant applies to
materials owned by the copyright holder. Third-party datasets and
models, derived labels and predictions, and the manuscript are outside
this grant and remain subject to their applicable terms.
