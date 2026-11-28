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

## Running the code

Clone the repository with the folder name `arabic-counterfactual-distillation-code` and install the dependencies in [03_code/requirements.txt](03_code/requirements.txt). Obtain the MA'AKS and DialectSentEval inputs from the [MA'AKS source notes](02_data/raw/maaks/SOURCE.md) and [DialectSentEval source notes](02_data/raw/dialect/SOURCE.md).

The [Colab notebooks](03_code/notebooks/) document preparation (01), development, protocol freeze and factorial training (02–04), analysis (05), and the exploratory correction follow-up (06–10). The setup cell identifies the working copy using the follow-up protocol marker at `09_pairwise_correction/protocol/study2.json`. The follow-up protocol marker is included. Historical freeze and decision files, split identifiers, cached teacher scores and archived predictions are kept in the restricted research archive. The notebooks requiring those inputs will stop if the inputs are missing. This release documents and supplies the experiment code. Reproducing the published contrasts from saved predictions requires the restricted artifacts.

## License

The original software and its documentation are under the [MIT License](LICENSE). Third-party data and models retain their original terms.
