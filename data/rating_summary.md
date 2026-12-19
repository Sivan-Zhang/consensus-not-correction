# Blinded material-review audit

This file records the completed human audit of the 36 bilingual topic--set--condition packets used in the experiment.

## Evidence sources

- Primary reviewer 1: `outputs/blind_review_packet_zh_v1/material_blinded_review_bilingual.csv` (GB18030 encoding)
- Primary reviewer 2: `盲审材料反馈第二份material_blinded_review_bilingual.xlsx`
- Blinded adjudication: user-provided responses for CASE-001 through CASE-003, mapped through the confidential case key

Agreement coefficients below use only the two primary reviewers. The third reviewer is used only to resolve flagged packets.

## Two-reviewer agreement

| Measure | Exact agreement | Within one scale point | Mean absolute difference | Agreement coefficient |
|---|---:|---:|---:|---|
| Directional balance | 50.0% | 94.4% | 0.5556 | Linear-weighted kappa = 0.5833 |
| Argument quality | 50.0% | 91.7% | 0.5833 | Linear-weighted kappa = 0.1064 |
| Credibility | 47.2% | 94.4% | 0.5833 | Linear-weighted kappa = 0.0000 |
| Loaded tone | 100.0% | 100.0% | 0.0000 | Not estimable: both raters used one value |
| Understandability | 97.2% | not applicable | not applicable | Not informative under the observed prevalence |
| Factual/design problem | 100.0% | not applicable | not applicable | Not estimable: both raters marked every packet “no” |

Rater means were -0.0278 and +0.0278 for direction, 4.333 and 4.917 for argument quality, and 4.417 and 5.000 for credibility. The restricted range, especially reviewer 2's ceiling ratings, explains why raw near-agreement is more informative than kappa for quality and credibility.

No topic--set group failed the prespecified comparability check that the range of quality or credibility ratings across its three directional conditions should be no more than one point.

## Adjudication

| Packet | Reason for referral | Primary ratings | Third rating | Decision |
|---|---|---:|---:|---|
| Memory replay, set A, balanced (BRIEF-004) | Direction difference greater than one point | +2, 0 | 0 | Balanced confirmed |
| Classroom wristband, set B, oppose-dominant (BRIEF-026) | Direction difference greater than one point | -2, 0 | -1 | Oppose-dominant confirmed |
| Memory replay, set A, oppose-dominant (BRIEF-003) | One initial understandability flag | 0, -1 | -1 | Direction confirmed; readability flag retained |

The reviewer who initially found BRIEF-003 difficult later reported understanding it after AI explanation. That AI-assisted follow-up is not counted as independent human comprehension evidence. It does not change the initial readability flag. Neither primary reviewer identified a factual or design problem in this packet, and its intended direction was confirmed independently.

## Final audit decision

- All 36 packets are retained in their intended directional classes after blinded adjudication.
- The classroom attention-monitoring wristband materials have completed adjudication and require no post hoc replacement.
- The one memory-replay readability flag is documented as a limitation of ease of reading, not as evidence of factual invalidity or directional misclassification.
