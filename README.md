<div align="center">

<a name="meherab"></a>
<a name="zero-gradient-mid-layer-evolutionary-homophilic-exploration-for-remote-sensing-adaptation-with-frozen-backbones"></a>
<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/meherab-mobile.svg">
  <img src="docs/assets/meherab.svg" width="100%" alt="MEHERAB — Zero-Gradient Mid-layer Evolutionary Homophilic Exploration for Remote-sensing Adaptation with Frozen Backbones. WACV 2027 · Applications Track · Accepted. A satellite scans farmland beside a river. Authors and affiliations are listed in the citation section.">
</picture>

[![Tests](https://github.com/meherabb/meherab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/meherabb/meherab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<!-- Previous submission badge retained for link compatibility.
[![Status](https://img.shields.io/badge/status-under%20review-orange.svg)](#)
-->

[Results](#headline-results) · [How it works](#how-it-works) · [Method](#method-in-brief) · [Replay the search](#replay-the-search) · [Explorer](#benchmark-explorer) · [Quickstart](#quickstart) · [Data](#results-data) · [Authors and citation](#citation)

</div>

## Overview

**Can mid-layer features improve remote sensing classification without updating the vision transformer?**

On **EuroSAT**, blocks 1–4 separate land-cover classes more clearly than the final block. Their Fisher discriminant ratio is **2.32×** as high. MEHERAB uses a small labeled sample to find useful features inside a frozen vision transformer. It searches for three operations without taking any gradient steps.

We concatenate the transformed features with the final-block features and fit a linear classifier. On EuroSAT, this raised mean accuracy from **92.52% to 95.74%**.

<p align="center">
  <a href="#the-selected-eurosat-pathway">
    <img src="docs/assets/eurosat-path.svg" width="100%" alt="EuroSAT pathway. A rank-8 PCA blend on blocks 1–4, variance selection and a rank-8 blend on blocks 5–10, and retained block 11 features feed the probe. The mean gain was 3.22 percentage points.">
  </a>
</p>

<details>
<summary><strong>How much did we gain by adding mid-layer features alone?</strong></summary>

| EuroSAT · ViT-B/16 | Final block | Routing alone | MEHERAB |
|:--|--:|--:|--:|
| Top-1 accuracy | 92.52% | 95.14% | **95.74%** |
| Gain over LP | — | +2.62 pp | **+3.22 pp** |

Routing alone adds the best unmodified cluster to the final block. This recovers **81.4%** of the gain over the linear probe (LP) on EuroSAT and just **3.5%** on RESISC45.

</details>

<details>
<summary><strong>Inspect the block similarities and feature embeddings from Figure 1</strong></summary>

The [12 × 12 EuroSAT similarity matrix](results/figure_data.json) compares the features from each pair of transformer blocks. Brighter cells indicate greater similarity. The bars show how clearly each cluster separates land-cover classes.

<p align="center">
  <img src="docs/assets/eurosat-cka.svg" width="100%" alt="EuroSAT linear CKA and Fisher discriminant ratios. Blocks 1–4 score 0.8899, versus 0.3841 for the final block. The ratio is 2.32.">
</p>

<p align="center">
  <a href="figures/fig1_representational_geometry.pdf">
    <img src="figures/fig1_representational_geometry.png" width="850" alt="EuroSAT block similarities, the two clusters linked by Fisher score, and the feature embeddings before and after MEHERAB">
  </a>
</p>

*Figure 1. On EuroSAT, the heatmap reveals four groups of blocks. The dashed edge links the two groups with the highest Fisher scores. The last panel shows the embeddings before and after transformation.*

</details>

## Headline results

MEHERAB beat the final-block linear probe (LP) on **three of four remote sensing datasets**. The table reports top-1 accuracy on frozen ViT-B/16 over five seeds. The deficit ratio γ compares class separation in the best cluster with class separation in the final block. The random RASS baseline samples three [feature operations](#method-in-brief) per seed.

| Dataset | γ | LP | Random RASS | MEHERAB, mean ± SD | Gain over LP |
|:--|--:|--:|--:|--:|--:|
| EuroSAT | 2.32 | 92.52% | 95.08% | **95.74 ± 0.21%** | **+3.22 pp** |
| PatternNet | 2.46 | 95.24% | 97.64% | **97.66 ± 0.57%** | **+2.42 pp** |
| RESISC45 | 1.78 | 74.94% | 79.10% | 78.38 ± 1.15% | **+3.44 pp** |
| UCMerced | 1.73 | 94.84% | 95.56% | 94.29 ± 0.40% | −0.56 pp |

We calculate gains before rounding the means. **pp** means percentage points. UCMerced uses the same 252 test images in every seed.

**Which gains held up?** All three positive gains over LP passed the Bonferroni cutoff of 0.0125 in [two-sided paired tests](results/table5_significance.csv). The gains over random RASS on EuroSAT (*p* = 0.01361) and PatternNet (*p* = 0.88992) did not pass that cutoff. Random RASS led by 1.27 pp on UCMerced (*p* = 0.00284).

<details>
<summary><strong>Compare all 10 datasets and all 6 methods</strong></summary>

<p align="center">
  <a href="figures/fig2_main_results.pdf">
    <img src="figures/fig2_main_results.png" width="850" alt="Top-1 accuracy for five baselines and MEHERAB across all ten benchmarks">
  </a>
</p>

On Aircraft, MEHERAB reached 37.10%. That is **1.32 pp above LP** and **5.98 pp below LoRA**. On DTD, MEHERAB gained 1.86 pp over LP even though γ was 1.00.

[Main results](results/table1_main_results.csv) · [Per-seed scores](results/all_results.json)

</details>

### Where do the gains come from?

Adding the best unmodified cluster to the final block recovered **81.4% of the EuroSAT gain**. On RESISC45, routing alone added only **0.12 pp**. The three selected transformations added another **3.32 pp**.

<p align="center">
  <a href="docs/assets/routing.svg">
    <img src="docs/assets/routing.svg" width="100%" alt="Routing alone versus full MEHERAB, in percentage points over LP. EuroSAT +2.62 to +3.22, PatternNet +2.12 to +2.42, RESISC45 +0.12 to +3.44, UCMerced −1.83 to −0.56.">
  </a>
</p>

<details>
<summary><strong>Read the routing ablation from Section 3.5</strong></summary>

The last column shows how much the selected transformations add to routing alone.

| Dataset | Routing vs. LP | Full method vs. LP | Full method vs. routing |
|:--|--:|--:|--:|
| EuroSAT | +2.62 pp | +3.22 pp | +0.60 pp |
| PatternNet | +2.12 pp | +2.42 pp | +0.30 pp |
| RESISC45 | +0.12 pp | +3.44 pp | +3.32 pp |
| UCMerced | −1.83 pp | −0.56 pp | +1.27 pp |

On RESISC45, random RASS averaged 79.10%, ahead of MEHERAB at 78.38%. Here the gain over LP came largely from transforming the features. The test gives little evidence for an advantage from evolutionary selection.

</details>

### MEHERAB vs. gradient-based PEFT

The paper evaluates three parameter-efficient fine-tuning (PEFT) methods. LoRA, a bottleneck adapter and CLIP-Adapter train on **frozen final-block features** for 80 epochs per seed. MEHERAB searches once per dataset and reuses the operations across seeds. Each evaluation fits its own classifier.

MEHERAB outperformed both feature-space LoRA and the bottleneck adapter on EuroSAT and PatternNet at the corrected threshold. The paper treats CLIP-Adapter as a separate, post-hoc comparison.

| EuroSAT classifier training set | LP | Feature-space LoRA | MEHERAB |
|:--|--:|--:|--:|
| 50 labels · one seed | 76.4% | 75.2% | **82.6%** |
| 2,000 labels · five-seed mean | 92.52% | 93.72% | **95.74%** |

With 50 labels for the classifier, MEHERAB gained **6.2 pp over LP** and **7.4 pp over LoRA**. The earlier search used **256 labeled EuroSAT images**.

<details>
<summary><strong>Does the EuroSAT gain transfer across backbones?</strong></summary>

| Frozen backbone | MEHERAB | Gain over that backbone’s LP |
|:--|--:|--:|
| ViT-B/16 | 95.74% | +3.22 pp |
| DINOv2-B | 96.10% | +2.66 pp |
| ViT-S/16 | 94.86% | +1.52 pp |

Each row uses its own final-block baseline (Table C.4).

[Backbone comparison](figures/figC2_backbone_comparison.png) · [Feature embeddings on three remote sensing datasets](figures/figF8_tsne_remote_sensing.png)

</details>

## How it works

### Which blocks should we use?

The Fisher discriminant ratio (FDR) measures between-class scatter relative to within-class scatter. We compare the best cluster with the final block using the same labeled proxy set.

$$
\gamma = \frac{\max_k \mathrm{FDR}(v_k)}{\mathrm{FDR}(\text{final block})}
$$

On EuroSAT, the best cluster scores 0.890 and the final block scores 0.384. That gives **γ = 2.32**. The corresponding gain in accuracy was **3.22 percentage points**.

<p align="center">
  <a href="figures/fig4_deficit_ratio_analysis.pdf">
    <img src="figures/fig4_deficit_ratio_analysis.png" width="850" alt="Accuracy gain versus the FDR deficit ratio across ten datasets, with per-cluster FDR profiles">
  </a>
</p>

Across ten datasets, γ correlated with the gain over LP (Spearman ρ = 0.648, *p* = 0.043). The 95% bootstrap interval [−0.05, 0.96] includes zero.

**When to try MEHERAB.** Estimating γ on a small labeled set took about ten seconds in the paper. If γ exceeds 1.5, compare MEHERAB with LP. Near 1, include a trainable adapter. Treat 1.5 as an empirical guide. On UCMerced, γ reached 1.73 and accuracy still fell by 0.56 pp.

### The selected EuroSAT pathway

The graph links the two highest-scoring clusters, blocks 1–4 and block 0. Cross-Fuse uses that edge. The [three operations selected for EuroSAT](results/all_results.json) act on individual clusters, so they can draw on blocks 5–10 as well. Block 11 always contributes its original features.

| Source | Selected operation | What reaches the classifier |
|:--|:--|:--|
| Blocks 1–4 | Adapter-Inject · rank 8 | Original features blended with a PCA reconstruction |
| Blocks 5–10 | Semantic-Compress · 50% | Half of the dimensions, selected by variance |
| Blocks 5–10 | Adapter-Inject · rank 8 | A PCA blend of the full cluster vector |
| Block 11 | Retained | The final-block features used by LP |

<details>
<summary><strong>Trace the features through the classifier</strong></summary>

```mermaid
flowchart TD
    V["Frozen ViT-B/16"] --> A["Blocks 1–4"]
    V --> B["Blocks 5–10"]
    V --> F["Final block 11"]
    A --> P["PCA blend, rank 8"]
    B --> S["Keep 50% by variance"]
    B --> Q["PCA blend, rank 8"]
    P --> J["Concatenate features"]
    S --> J
    Q --> J
    F --> J
    J --> L["Linear probe · 95.74%"]
    classDef base fill:#102F52,stroke:#5682AB,color:#FFFFFF
    classDef cluster fill:#DDF5EF,stroke:#0F766E,color:#074E49
    classDef op fill:#EBE8FF,stroke:#7464B0,color:#392F73
    classDef result fill:#00685E,stroke:#009687,color:#FFFFFF
    class V,F base
    class A,B cluster
    class P,S,Q op
    class J,L result
```

</details>

## Method, in brief

<details>
<summary><strong>See how the labeled proxy set guides the search</strong></summary>

```mermaid
flowchart TD
    A["Frozen features from 12 blocks"] --> B["Group blocks by CKA"]
    B --> C["Score 4 clusters with proxy labels"]
    C --> D["Compare with the final block"]
    D --> E["γ suggests when to try routing"]
    C --> F["Link the top two clusters"]
    F --> G["Search triples of RASS operations"]
    G --> H["Rank by MDS on the proxy set"]
    H --> I["Reuse one triple across five seeds"]
    classDef base fill:#102F52,stroke:#5682AB,color:#FFFFFF
    classDef guide fill:#DDF5EF,stroke:#0F766E,color:#074E49
    classDef search fill:#EBE8FF,stroke:#7464B0,color:#392F73
    class A,B,C base
    class D,E guide
    class F,G,H,I search
```

The green branch estimates γ. The purple branch selects operations. The benchmark runs the search on all ten datasets, including those with γ near 1.

</details>

1. **Group the blocks.** Extract class tokens from 12 frozen ViT blocks. Use linear centered kernel alignment (CKA) and average-linkage clustering to form four groups. Average the features within each group.
2. **Build the graph.** Score each cluster with labeled proxy data. Across the ten reported runs, no tested cluster combination cleared the 0.005 gain threshold, so the graph connected the two highest-FDR nodes.
3. **Search for three operations.** The Modality Discriminability Score (MDS) gives equal weight to a reward for class separation and a penalty for feature drift. It uses proxy labels without fitting a classifier for each candidate.
4. **Fit the probe.** Concatenate the three outputs with the final-block features, standardize, retain up to 128 principal components and fit logistic regression. Three-fold cross-validation selects the regularization strength.

| RASS operation | What it does | Search choices |
|:--|:--|:--|
| Adapter-Inject | Mixes 70% of the original vector with 30% of its PCA reconstruction | Rank 4, 8 or 16 |
| Semantic-Compress | Keeps high-variance dimensions in clusters with multiple blocks | 50%, 75% or 100% |
| Cross-Fuse | Normalizes the two linked vectors and averages them | One graph edge |

<details>
<summary><strong>Why routing, label count and baseline accuracy matter</strong></summary>

Section 3.6 separates the error of the best linear classifier on a representation from the cost of learning it with finite data.

- **Class separation.** Under the paper’s Gaussian assumptions, stronger Fisher separation can lower linear-probe error. Near the accuracy ceiling the remaining gain can be small.
- **Redundancy.** Proposition 2 analyzes exact CKA equality. The single edge observed on all ten benchmarks is an empirical result.
- **Label budget.** Proposition 3 explains why fitting more parameters can hurt with few examples. The EuroSAT low-label result comes from one seed.

</details>

[docs/METHOD.md](docs/METHOD.md) · [docs/PAPER_MAP.md](docs/PAPER_MAP.md)

## Replay the search

<p align="center">
  <a href="results/all_results.json">
    <img src="EuroSAT_Search.gif" width="900" alt="EuroSAT over 15 generations. The best proxy score increases from 0.4795 to 0.4797 while the population mean rises from 0.4144 to 0.4750.">
  </a>
</p>

The best Modality Discriminability Score (MDS) barely changed after the first generation, from **0.4795 to 0.4797**. Meanwhile, the population mean rose from **0.4144 to 0.4750**. These are saved proxy scores. We measured test accuracy separately.

### Benchmark explorer

Open [the interactive explorer](docs/explore.html) in a browser after downloading the file or cloning the repository. On GitHub, choose **Download raw file** from the file view. The explorer works offline and requires no installation.

- Choose any of the **10 datasets** and compare MEHERAB with any of the five baselines.
- Play, pause or scrub through **15 generations** of search.
- Inspect the selected operations and all **30 accuracy scores** per dataset.

Try switching the baseline from **Linear probe** to **Random RASS** on RESISC45. MEHERAB gains 3.44 pp over the linear probe but trails random RASS by 0.72 pp.

<details>
<summary><strong>Replay the four remote sensing searches in a terminal</strong></summary>

Run this in Bash from the repository root with Python 3.10+. It replays the saved generation scores and recomputes the four accuracy gains. It needs no GPU, dataset download or package installation.

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import mean
from time import sleep

runs = json.loads(Path("results/all_results.json").read_text(encoding="utf-8"))
for name in ("EuroSAT", "PatternNet", "RESISC45", "UCMerced"):
    row = runs[name]
    history = row["gen_best"]
    for step, score in enumerate(history, 1):
        print(f"\r{name:11} {step:2}/{len(history)}  Best MDS {score:.4f}"
              f"  Mean {row['gen_mean'][step - 1]:.4f}",
              end="", flush=True)
        sleep(0.06)
    lp, full = mean(row["lp"]), mean(row["meherab"])
    print(f"   {lp:.2f}% -> {full:.2f}%   {full - lp:+.2f} pp")
PY
```

</details>

<details>
<summary><strong>Inspect search dynamics, proxy quality and compute cost</strong></summary>

![Best MDS by generation and sensitivity to the number of clusters](figures/figF9_search_dynamics.png)

On EuroSAT, 19 operations give 5,814 ordered triples without replacement. In each of 15 generations, the search keeps five of 20 candidates and uses tournament selection, crossover and mutation to generate 15 children.

| Dataset | Proxy labels | One search on a T4 |
|:--|--:|--:|
| EuroSAT | 256 | 145.6 s |
| PatternNet | 304 | 145.9 s |
| RESISC45 | 360 | 173.9 s |
| UCMerced | 256 | 177.3 s |

These times cover search only. Across all ten datasets the range was 145.6–228.4 seconds.

**Can MDS find the best candidates?** In a separate test of 50 triples per dataset, MDS correlated with accuracy on EuroSAT (ρ = 0.508) and RESISC45 (ρ = 0.696). On both datasets, none of the top five by MDS appeared in the top five by accuracy.

![Proxy rankings and accuracy for sampled candidates](figures/fig3_proxy_validation.png)

</details>

<details>
<summary><strong>Animate the EuroSAT search in Matplotlib</strong></summary>

After [installation](#installation), run this in a Python session with a graphical display. The curves show proxy scores across generations. Accuracy is evaluated separately.

```python
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

run = json.loads(Path("results/all_results.json").read_text())["EuroSAT"]
best, avg = run["gen_best"], run["gen_mean"]
fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
ax.set(xlim=(0.7, len(best) + 0.3), ylim=(min(avg) - 0.005, max(best) + 0.005),
       xlabel="Generation", ylabel="Modality Discriminability Score")
ax.set_xticks([1, 3, 6, 9, 12, 15])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
top, = ax.plot([], [], "o-", lw=2.5, color="#00796B", label="Best")
pop, = ax.plot([], [], "s-", lw=2.5, color="#4656B9", label="Population mean")
ax.legend(loc="lower right", frameon=False)

def update(n):
    top.set_data(range(1, n + 1), best[:n])
    pop.set_data(range(1, n + 1), avg[:n])
    ax.set_title(f"EuroSAT  ·  Generation {n:02d} / {len(best)}",
                 loc="left", weight="bold", color="#102F52", pad=14)
    ax.set_title(f"Best {best[n-1]:.4f}     Mean {avg[n-1]:.4f}",
                 loc="right", color="#314866", fontsize=11, pad=14)
    return top, pop

animation = FuncAnimation(fig, update, frames=range(1, len(best) + 1),
                          interval=350, repeat_delay=1500)
plt.show()
```

</details>

## Installation

From the repository root, install the package in editable mode.

```bash
pip install -e .
```

<details>
<summary><strong>Use Conda</strong></summary>

```bash
conda env create -f environment.yml
conda activate meherab
pip install -e .
```

</details>

## Quickstart

**Run the 22 CPU tests.** The tests use synthetic inputs.

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

**Run the EuroSAT experiment.** The runner initializes dataset loaders before applying `--datasets`, so it can attempt other downloads.

```bash
python scripts/run_main_experiment.py --output-dir outputs/ --datasets EuroSAT
```

**Run the full Table 1 benchmark.** Reusing the output directory skips completed datasets. Use a fresh directory for a new configuration.

```bash
python scripts/run_main_experiment.py --output-dir outputs/
```

Check `outputs/results/all_results.json` for all ten dataset keys. The runner logs to `outputs/logs/run_main_experiment.log`. See [docs/REPRODUCING.md](docs/REPRODUCING.md) for setup and runtime estimates.

<details>
<summary><strong>Reproduction notes for the released code</strong></summary>

- **Search budget.** Section 3.5 reports 20 × 15 = 300 evaluations. The [search loop](src/meherab/search/evolutionary.py) scores 20 initial candidates and 15 children in each of 15 rounds. Reusing five elite scores gives **245 MDS calls** under the default settings. A fresh search can select a different triple.
- **Sampling.** Section 3.2 describes disjoint proxy and probe sets. The [released sampler](src/meherab/data/extraction.py) draws both from the training pool without explicitly excluding proxy indices. Check overlap when reproducing that protocol.
- **Evaluation.** The selected operation triple stays fixed. The [transform](src/meherab/rass/transform.py) fits PCA bases and dimension indices on each training split and applies them to its test split.
- **Extended experiments.** [notebooks/meherab_pipeline.py](notebooks/meherab_pipeline.py) contains the backbone, low-label and ablation experiments. The triple-quoted string at line 3676 lacks a closing `"""`. Close it at the end of the file and review the Kaggle paths before running `python notebooks/meherab_pipeline.py`.

</details>

## Repository structure

<details>
<summary><strong>Browse the project</strong></summary>

| Component | Files and directories |
|:--|:--|
| Python package | [src/meherab/](src/meherab/) |
| Configuration | [config.py](src/meherab/config.py) · [configs/default.yaml](configs/default.yaml) |
| Frozen features | [backbone.py](src/meherab/backbone.py) · [data/](src/meherab/data/) |
| Method | [graph/](src/meherab/graph/) · [rass/](src/meherab/rass/) · [search/](src/meherab/search/) |
| Evaluation | [baselines/](src/meherab/baselines/) · [eval/](src/meherab/eval/) · [tests/](tests/) |
| Visualizations | [viz/](src/meherab/viz/) · [figures/](figures/) (14 PNG/PDF pairs) |
| Interactive results | [Offline explorer](docs/explore.html) · [README graphics](docs/assets/) · [EuroSAT replay](EuroSAT_Search.gif) |
| Experiments | [scripts/run_main_experiment.py](scripts/run_main_experiment.py) · [notebooks/meherab_pipeline.py](notebooks/meherab_pipeline.py) |
| Setup | [pyproject.toml](pyproject.toml) · [environment.yml](environment.yml) |
| Reference | [docs/](docs/) · [results/](results/) · [CITATION.cff](CITATION.cff) · [LICENSE](LICENSE) |

</details>

## Results data

| Question | Repository file |
|:--|:--|
| What happened in each seed and generation? | [Per-seed results and selected triples](results/all_results.json) |
| Which blocks formed each cluster? | [Figure data and CKA matrices](results/figure_data.json) |
| How did all six methods compare? | [Main results](results/table1_main_results.csv) |
| How well did MDS rank candidates? | [Proxy validation](results/table2_proxy_validation.csv) |
| How long did each search take? | [Compute profile](results/table3_compute_profile.csv) |
| Which differences passed the paired tests? | [Significance tests](results/table5_significance.csv) |
| Which operation families appeared? | [Operation counts](results/table_appendixE7_pathways.csv) |

## Citation

Md Muntaqim Meherab¹ · Mahathir Muhammad¹ · Nuruzzaman Faruqui² · Md Sumon Reza³<br>
Salman¹ · Md Abdullah Al Maruf¹ · Sheak Rashed Haider Noori¹

<sub>¹ Daffodil International University &nbsp; · &nbsp; ² Monash University &nbsp; · &nbsp; ³ Trine University</sub>

```bibtex
@InProceedings{Meherab_2027_WACV,
    author    = {Meherab, Md Muntaqim and Muhammad, Mahathir and Faruqui, Nuruzzaman and Reza, Md Sumon and Salman, Salman and Al Maruf, Md Abdullah and Noori, Sheak Rashed Haider},
    title     = {Zero-Gradient Mid-layer Evolutionary Homophilic Exploration for Remote-sensing Adaptation with Frozen Backbones},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {6878-6886}
}
```

## License

Released under the [MIT License](LICENSE).
