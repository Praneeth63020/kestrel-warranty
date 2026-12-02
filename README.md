# Kestrel Home: warranty claim review (Variant C)

A model that scores warranty claims for fraud before payout, a small service with one screen that explains each score,
and the evidence for how well it works and how often it doesn't.

| File | What it is |
|---|---|
| `predictions.csv` | Score for every unlabelled claim (`claim_id,score`, higher = more likely fraud) |
| `MEMO.md` | One-page memo to Ritu: the decision, the number, the rupees, next week |
| `EVIDENCE.md` | Walk-forward results, failure modes, data issues, expected score on the unlabelled set |
| `DECISIONS.md` | What was unclear in the brief and what I decided |
| `kestrel/` | Features, model, backtest, evidence, service code |
| `app/` | HTTP server (Python standard library) and the screen |

## Run it on a clean machine

Needs Python 3.10+ and no API keys.

```bash
git clone <this repo> && cd kestrel-warranty
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# The data pack is not in the repository (policy §10). Copy its CSVs into data/ with these names:
#   data/train.csv  data/test.csv  data/partners.csv  data/products.csv  data/sample_submission.csv
# (the pack's files are named <uuid>-train.csv, <uuid>-test_unlabelled.csv, etc.)
python scripts/import_pack.py /path/to/unzipped/pack       # does the renaming for you

python app/server.py                                      # trains the model on first start (~5 s)
# open http://localhost:8000
```

If `data/` is empty the server still starts. `/health` and `/score` then return a clear "data not found, copy the pack into
data/" message instead of a score.

### The endpoint

`POST /score` with one claim as JSON (same fields as the CSVs, without `is_fraud`):

```bash
curl -s localhost:8000/score -H 'Content-Type: application/json' -d '{
  "claim_id":"WC712780","submitted_at":"2026-08-28 10:50","partner_id":"SP3160","sku":"KH-WP-02",
  "product_serial":"KH695571673","days_since_purchase":109,"claim_amount_inr":1680,
  "photo_attached":"N","partner_inspected":"N","claim_description":"burning smell",
  "inspector_note":"","customer_prior_claims":1}'
```

Returns `score` (estimated chance of fraud), `risk_band`, `recommendation` (HOLD / DO NOT AUTO-APPROVE / PAY + audit / PAY),
`expected_net_saving_if_reviewed_inr`, `reasons` and `counter_reasons` in plain sentences, and `warnings`. Bad input gets a
422 with the field at fault. Other routes: `GET /` (the screen), `GET /example?claim_id=…` (loads a claim from the
unlabelled set into the screen), `GET /health`.

![screen](reports/screen.png)

## Reproduce everything

```bash
python -m kestrel.train                                            # predictions.csv + model/
python -m kestrel.backtest hybrid,gbm:all,logreg:all month          # reports/backtest_month.csv  (~30 s)
python -m kestrel.backtest hybrid,hybrid:gbm_only,gbm:all,gbm:crm_only,logreg:all half   # reports/backtest_half.csv
python -m kestrel.evidence                                         # reports/evidence.json + charts (~1 min)
```

## How the model works

- **Features**, all computed only from what was known when the claim arrived: amount and amount as a share of list price;
  under or just below the Rs 2,000 auto-approval limit; inspection, photo and note; customer's earlier claims; days since
  purchase vs warranty; partner age and type; the partner's confirmed frauds so far, including in the last 120 days;
  partner claim volume and share of auto-approved claims; repeat serials, including at other partners. Investigation
  outcomes are assumed known 30 days after a claim.
- **Model:** gradient boosting (scikit-learn, 3 seeds averaged, post-May claims weighted 10×), combined with a partner-level
  estimate for auto-approved claims: of this partner's investigated auto-approved claims, how many were fraud, shrunk towards
  the 3.2% base rate. The final score is the larger of the two. The partner estimate is what makes it work after the May
  policy change (24 vs 17 of 36 frauds caught).
- **Reasons:** for each group of inputs, the score is recomputed with that group set to a typical genuine claim's values. The
  groups that move it most are shown as sentences. No language model is involved.
- **Validation:** walk-forward by month and half-month, never a random split. See `EVIDENCE.md`.

## Data handling

Policy §10 says customer and operational data must not go to public repositories, but the submission form requires a public
repository link. Decision: publish only what the brief requires and keep everything else out.
- `data/` (raw claims), `model/` and the client brief are git-ignored. No customer fields, serials or claim amounts are published,
  apart from the one worked example below.
- `predictions.csv` (claim id and score only) is committed because the brief requires it.
- Partner IDs in the memo and evidence are replaced by Partner A–O; the real IDs go to the client directly. The key from ID to
  letter is kept in `data/partner_labels.json`, which is git-ignored and not in the code.
- The working example in this README and the screenshot use one real record, because the demo has to run against the pack.

In a real engagement this repository would be private.
