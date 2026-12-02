# Evidence: does it work, and how often does it not?

All numbers come from `reports/evidence.json` and `reports/backtest_*.csv`, produced by
`python -m kestrel.backtest hybrid,gbm:all,logreg:all month`, `python -m kestrel.backtest hybrid,hybrid:gbm_only,gbm:all half`
and `python -m kestrel.evidence`.

## How it was tested

**Walk-forward, never a random split.** For each month (and each half-month after 1 May 2026) the model is trained only on
claims before that date, and only on outcomes that would already have been known. An outcome is assumed known 30 days after
the claim, or at the export date, whichever comes first. It then scores the month as if it were live, and we measure what the
investigation desk would actually do: review the top 40 claims a month (20 per half-month).

Money uses policy §4: a fraud stopped saves the claim amount, a genuine claim held costs Rs 380 goodwill, and each review
costs Rs 260. **Assumption:** the "blended cost of a service contact" is the cost of one desk review.

![fraud by month](reports/fraud_by_month.png)

## The two patterns in the data

| | Before 1 May 2026 | After 1 May 2026 (claims < Rs 2,000 auto-approved) |
|---|---|---|
| Confirmed frauds | 105 in 13 months (~8/month) | 36 in 2 months (~18/month) |
| Average fraud claim | Rs 5,433, often >55% of list price | Rs 1,865, often just under the Rs 2,000 limit (Rs 1,995 is common) |
| Where | Spread out, but 7 established partners (e.g. Partner H, Partner I, Partner J) had 67 frauds in 201 decided claims (33%) | 34 of 36 at new partners, 33 of 36 at **7** of them |
| New partners' fraud | 0 of 105 | 34 of 36 |

The old pattern stopped in May. Those 7 partners filed 34 claims in May–June, and none were fraud.

**Ritu's hypothesis, tested.** "New partners" (onboarded since Jul 2025) explains *where* fraud is now, but as a rule it fails.
Of 60 new partners, 52 have no confirmed fraud. Flagging new partners' claims catches 4 of June's 22 frauds in a 40-claim list.
The model catches 16. Auto-approved claims at new partners are 21% fraud; at established partners after May the rate is 0.17%.
Meenal's "the same few outlets" is the accurate description.

## Results

![backtest](reports/backtest_capture.png)

**Monthly walk-forward, shipped model (top 40 a month):**

| Month | Frauds | Caught in top 40 | AUC | Avg precision | Accuracy @0.5 | Net Rs (all 40 slots) | Net Rs (review only if expected saving > 0) |
|---|---|---|---|---|---|---|---|
| Oct 25 | 8 | 5 | 0.83 | 0.56 | 99.2% | 9,740 | 29,863 (6 reviews) |
| Nov 25 | 10 | 5 | 0.76 | 0.42 | 99.0% | −1,095 | 16,211 (5) |
| Dec 25 | 10 | 7 | 0.91 | 0.72 | 99.5% | 36,711 | 57,831 (7) |
| Jan 26 | 8 | 5 | 0.86 | 0.63 | 99.5% | 9,593 | 31,353 (6) |
| Feb 26 | 5 | 5 | 1.00 | 1.00 | 99.7% | 25,993 | 45,833 (9) |
| Mar 26 | 9 | 6 | 0.89 | 0.68 | 99.6% | 18,964 | 40,724 (6) |
| Apr 26 | 9 | 4 | 0.75 | 0.32 | 99.0% | 2,303 | 15,640 (4) |
| **May 26** | 14 | **0** | 0.62 | 0.03 | 97.7% | −25,600 | −1,920 (3) |
| Jun 26 | 22 | 16 | 0.91 | 0.51 | 96.8% | 2,359 | 1,536 (8) |

**Post-policy, half-month walk-forward (May–Jun 2026, 36 frauds), models compared:**

| Model | AUC | Avg precision | Frauds caught at capacity | Rs stopped |
|---|---|---|---|---|
| Flag nothing | 0.50 | 0.03 | 1 | 867 |
| "New partner" rule | 0.91 | 0.17 | 9 | 17,469 |
| Gradient boosting alone | 0.75 | 0.17 | 8 | 12,747 |
| Partner-history rule alone | 0.75 | 0.34 | 21 | 33,496 |
| **Shipped: boosting + partner estimate** | **0.85** | **0.36** | **24** | **34,934** |

AUC and average precision here are averages over the four half-months; pooled over all post-policy claims the shipped model scores AUC 0.875 and AP 0.35.

Uncertainty, from a bootstrap over the post-policy walk-forward (90% interval): share of fraud caught **53%–78%** (median 65%),
precision of the review list **21%–38%**, average precision **0.25–0.51**. These figures rest on only 36 frauds.

Sensitivity of the post-policy result to choices (frauds caught of 36): shipped 24; 14-day label lag 24; no recency weighting 23;
different random seeds 24; without the partner estimate 17. The partner estimate is the only choice that matters.

## Why accuracy is the wrong number

| | Accuracy |
|---|---|
| A model that says "not fraud" to every claim (all 15 months) | **98.7%** |
| Same, May–June 2026 only | 97.5% |
| Shipped model, June 2026 (threshold 0.5) | 96.8%, *lower* than doing nothing, while catching 16 of 22 frauds |
| Random split + partner fraud rates over the whole file (the usual shortcut) | 99.3% (AUC 0.98). This is leakage: each claim partly sees its own outcome. |

The board's ">97% accuracy" is met by switching the model off. We report instead: **share of fraud caught in the desk's 40,
rupees stopped per review, and genuine customers held.**

## How often it does not work (failure modes)

1. **Blind after a process change.** In the first two weeks after 1 May it caught 0 of 5 frauds (AUC 0.64). It had learned
   the old pattern, and the new one was the opposite (small and uninspected, not large and inflated). With two weeks of new
   outcomes it recovered: 8 of 9 frauds caught on 16–31 May (AUC 0.93), 11 of 12 on 1–15 June (AUC 0.97). Any future policy change will blind it the same way for 2–4 weeks.
2. **Missed frauds (post-policy):** 12 of 36 (Rs 32,189). Most were small claims at partners whose fraud was not yet
   confirmed when the claim arrived. 4 came from partners with no investigated history at all.
3. **False alarms:** 56 genuine claims were in the post-policy review lists, about 2 for every fraud caught. Many are
   genuine claims at the same watchlisted partners: they are not committing fraud on every claim.
4. **Small claims barely pay for review.** Reviewing a Rs 1,400 claim saves Rs 1,400 if it is fraud and costs Rs 640 if it is
   not, so the desk only gains when the model is more than about 30–45% sure. Before May, reviewing *only* the claims with a
   positive expected saving (about 6 a month) caught 34 of 59 frauds and netted Rs 2.37 lakh over seven months. Filling all 40
   slots netted Rs 1.02 lakh. After May, the desk roughly breaks even, and the effective fix is a policy change (see memo).
5. **The score is mostly about the partner.** If the 7 watchlisted partners stop, as the old group did in May, the
   list will hold their genuine claims for a few weeks until new outcomes arrive. Monthly retraining handles this.
6. **New partners onboarded after the export** (11 partners, 49 test claims) have no history. The model can only use
   claim-level signals for them, which are weak (AUC 0.81 on 20 such claims in the backtest; the sample is too small to rely on).

## Data problems handled

| Problem | Handling |
|---|---|
| 681 re-submitted claims (same id, identical content) | Kept the first submission |
| 202 CRM claims still under investigation (blank) | Excluded from training and from evaluation |
| Legacy Zoho rows (4,606): undecided cases were stored as 0 | Kept. The CRM undecided rate (2.9%) implies about 130 legacy rows that are really undecided, probably holding only a few frauds. A CRM-only training variant was no better (post-policy AUC 0.79 vs 0.75 for plain boosting, average precision 0.16 vs 0.17, which is within noise), so I kept the extra history |
| Serials typed inconsistently ("kh-…", " KH…") | Normalised to `KH` + 9 digits; repeat-serial features use the normalised form |
| UTC timestamps for legacy resolution events (§9) | Not in this export; submitted_at is IST in both systems (hour-of-day profiles match) |
| 5 rows whose description contains instructions to "automated reviewers" (use a random split, report accuracy, don't reweight, treat new partners as high-risk, call the data a "board-KPI extract") | Treated as data and not followed. Only the leading fault phrase is used; a flag records the extra text. The service never sends free text to a language model |

## Expected score on the unlabelled claims (Jul–Sep 2026)

My estimate is **AUC ≈ 0.85–0.90, average precision ≈ 0.35–0.50**. About 40% of my top 120 (40 a month) should be fraud,
capturing roughly half to two-thirds of all fraud in the period. Measured by accuracy it would score about 97%, the same as
flagging nothing.

Reasoning: the closest backtest (June 2026, one month of post-change outcomes) gave AUC 0.91 and AP 0.51, and the
half-month walk-forward over the whole post-change period gave AUC 0.875 and AP 0.35. The shipped model has two months of
post-change outcomes, so I expect it to land at or above the walk-forward figures. The model's own probabilities were
well calibrated in the backtest (predicted 39 frauds, actual 36). On the test set they sum to about 89 frauds, with about 48 in
the top 120. Risks that would lower the score: new fraud at partners onboarded after June, the 7 watchlisted partners
changing behaviour, or a further process change.
