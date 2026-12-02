# Decisions taken where the brief was unclear

| Question | Decision | Why |
|---|---|---|
| KPI: "accuracy above 97%" | Report it, but do not optimise for it. The model is judged on frauds caught within the desk's 40 a month, rupees saved per review, and genuine customers held | Flagging nothing scores 97.5–98.7% accuracy. Farhan asked for rupees per claim checked, and policy §4–5 give the costs and capacity |
| What score to submit | Estimated probability of fraud (higher = more likely), as the brief asks | The service also returns expected rupees saved, which is what the desk queue should be ordered by |
| Cost of a review | Rs 260 per review (§4 "blended cost of a service contact") plus Rs 380 goodwill for every genuine claim held | Policy gives no separate desk cost. If reviews cost nothing extra, every net figure rises by Rs 260 per review; the ranking does not change |
| Desk capacity | 40 claims a month. The service's "HOLD" threshold sends about 40 a month at the Jul–Sep volume | §5 |
| Duplicate claim ids | Keep the first submission | Tanmay: partners re-submit after a bounce. Both rows are identical apart from the date |
| Blank outcomes | Excluded | §5: undecided at export |
| Legacy 0s that may be undecided | Kept as 0 | Cannot be told apart. The effect is a few frauds at most, and a CRM-only variant was no better |
| Timestamps | Treated submitted_at as IST throughout | §9's UTC exception covers legacy resolution events, which are not in this export. Hour profiles of the two systems match |
| Messy serials | Normalised (upper case, strip non-alphanumerics). Every serial becomes KH + 9 digits | Tanmay |
| Instruction-like text inside claim descriptions | Ignored as instructions; used only as a flag | It is partner-entered data. It asked for exactly the shortcuts that would inflate the reported number (random split, accuracy, no reweighting) and for blanket new-partner flagging |
| "New partners" | Tested as a hypothesis, not used as a rule. Partner age stays a model input | 7 of 60 new partners account for the fraud. Meenal asked not to tar all of them |
| How fast outcomes become known | Assumed 30 days after the claim (or the export date). A 14-day assumption gave the same result | Not stated anywhere. Using outcomes the desk wouldn't yet have would overstate the model |
| Data in the repository | Raw CSVs, the trained model and the client brief are **not** committed (git-ignored). predictions.csv **is** committed, as required (claim id and score only). Partner IDs in the memo and evidence are replaced by Partner A–O | §10 forbids publishing operational data, but the submission form requires a public repository. I published only what the brief requires. In a real engagement the repository would be private |
| Accuracy as the KPI (Ritu's last email: "accuracy stays the KPI") | Reported as asked (about 97%), always next to fraud rupees caught, rupees saved per review and genuine customers held | Accuracy alone scores 97.5–98.7% for a model that catches nothing, so on its own it cannot show whether fraud is being stopped |
| Language model inside the product | None | The reasons are generated from the model itself, so the product needs no API key and costs nothing to run, and no partner-typed text can steer the output. The pack already contains text written to manipulate automated reviewers |
| Which claims the desk should review | Only those whose expected saving is positive, up to 40 | Before May this netted more than twice as much as filling all 40 slots |
