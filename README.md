# SCSI-3 offline reproduction

In a fresh Python 3.12 environment (tested with 3.12.16), run these commands from the repository root. After installation, all scripts run offline without credentials or model calls.

```
python -m pip install -r requirements.txt
python paired.py
python verify.py
python figure_s2.py
python diagnostics.py
```

Outputs go to `results/` and are replaced on rerun. For the main numerical analysis alone, install NumPy 2.3.5 and run the first two scripts.

- `paired.py` writes `results.csv` for Tables 1–2, S2, S4–S5, S9–S10 and S13–S15. It resamples intact roots within model and topic 20,000 times (seed 20261214), using the same draws across arms and equal model weights. Pooled R1 correction advantage should be −0.015365 [−0.054428, 0.022135].
- `verify.py` checks 24,624 stances, 7,776 replay pairs, the December transcripts and the original correction contrasts. It prints agreement statistics for S7 and S12.
- `figure_s2.py` redraws Figure S2 as `K_by_arm.png` from the paired results. The other figures are in the LaTeX archive.
- `diagnostics.py` reproduces S3 and S6, reference reachability, the GLM longer-reflection comparison and 1,000 matched permutations (seed 20260827). The pooled social-pull coefficient is about 0.135449.

## Data dictionary

`data/measurements.csv` is keyed by model, topic, root, condition, round, arm and agent. The 108 roots each have four agents. Stances range from −5 to +5. T is the common T1 measurement (round 0). D and R are July discussion and reflection. A0 and R0 are December replays. A1 adds the transcript to private reflection. A2 removes speaker labels and reframes the discussion transcript as external notes.

`results.csv` gives estimates and 90% and 95% percentile limits by round, scope and metric. Differences are left minus right. The suffix diff means replay contrast minus July contrast.

- K is the reduction in mean absolute pairwise distance since T1. H and signed give absolute and signed movement of the group mean. SD is the population standard deviation. M0–M2 and K0–K2 index group means and convergence in support-dominant, balanced and oppose-dominant order.
- C is the reduction in absolute distance to the matched balanced mean. Fixed comparisons hold that reference at T1. C0/C1 and F0/F1 index support and opposition under dynamic and fixed references. A sums the absolute gaps. Span is support minus opposition. Retention divides discussion span by T1 span. Cross flags a negative direction-coded gap.

The JSONL files contain ordered messages, responses and metadata. July includes 64 examples (first successful record by model, stage, process and round for Agent_1 of carbon_tax__r000). December contains all 15,552 retained measurements, the last success per unit, stored as `data/december_retained.jsonl.gz`. `verify.py` reads that gzip file when the uncompressed `data/december_retained.jsonl` is absent. The material bank's status predates blinded review. See `ratings.csv` and `rating_summary.md` for the 36 reviewed packets (是 = yes, 否 = no).

The other CSV files contain the archived agent, root and replay comparisons, robustness and repeat-drift summaries, and the 24-root GLM sensitivity data. The release covers offline analysis of saved records. Provider collection scripts and credentials are excluded.
