# Tally: settlement reconciliation with costs and calibrated confidence

Tally matches card acquirer settlement records to a merchant's ledger. For every proposed match it gives a probability that actually holds up when you check it. Then it sends each record to auto match, human review or reject, whichever is cheapest in expectation. The auto match threshold is not a fixed number. It comes from two figures that finance can argue about: what one review costs, and what one wrong auto match costs.

Results on 93,656 settlement records that the model never saw during training:

| | |
|---|---|
| Records auto matched | 95.4%, at 99.73% precision |
| Calibration of the routed probability (ECE, 15 bins) | 0.0022, 95% CI 0.0017 to 0.0033 |
| Cost per record, threshold from the cost model | **$0.241** (CI 0.221 to 0.263) |
| Cost per record, hardcoded 0.9 / 0.5 | $0.343 (CI 0.314 to 0.374), 30% more |
| Cost per record, sending everything to review | $3.00 |

The threshold from the cost model lands where a brute force search over constant thresholds lands on the calibration split ($0.2414 vs $0.2409 on test). A hardcoded 0.9 gets worse as a wrong match gets more expensive. When a wrong match costs 107 times a review, the 0.9 policy costs 2.8 times as much.

```
┌───────────────┐   ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐   ┌────────────┐
│ settlement    │──▶│ blocking │──▶│ stage 1:     │──▶│ stage 2:     │──▶│ one to one│──▶│ route by   │──▶ journal
│ record (BRL,  │   │ ~38 cand.│   │ pair ranker  │   │ P(top 1 is   │   │ slots and │   │ expected   │    (append only,
│ net, k of n)  │   │ /record  │   │ (HGB)        │   │ right), q =  │   │ recalibrate│  │ cost       │     idempotent)
└───────────────┘   └──────────┘   └──────────────┘   │ P(any match) │   └───────────┘   └────────────┘
                                                      └──────────────┘
```

## Screenshots

The demo has two parts. The case study page reads every number from the evaluation report. The ops console is where an analyst works through the review queue. Start it with `uv run tally serve --demo --port 8765`, and see [The service and the demo](#the-service-and-the-demo) for details.

![Case study: results on held out records](docs/screenshots/01-case-study.png)

| | |
|---|---|
| ![Threshold calculator](docs/screenshots/02-threshold-calculator.png) | ![Results and the known limitation](docs/screenshots/03-results.png) |
| **Threshold calculator.** Change any of the four costs or the amount and both cut points move. | **Results.** Cost per record for every policy on the same test payouts. The weak spot, single instalment payments, is shown on the page itself. |
| ![A live call to the API](docs/screenshots/04-try-the-api.png) | ![Review queue](docs/screenshots/05-review-queue.png) |
| **Try it.** Sends a real record from the test period to `POST /v1/reconcile` and shows the decision and the live `/metrics`. | **Review queue.** One payout, replayed against the ledger as it was on that day. The least certain records come first. |
| ![Record drawer](docs/screenshots/06-record-drawer.png) | ![Policy](docs/screenshots/07-policy.png) |
| **Record panel.** Ranked candidates, the slot each one would take, and the cost of each action. In this one the proposed order's slot is already settled, so Accept is disabled. The service would return 409 anyway. | **Policy.** The threshold derivation with the live numbers filled in. |
| ![Evaluation](docs/screenshots/08-evaluation.png) | ![Journal](docs/screenshots/09-journal.png) |
| **Evaluation.** Reliability diagrams for the full range and for scores above 0.9, which is where the routing decisions happen. | **Journal.** Every model and analyst decision, in order. An analyst's entry keeps the note and what the model had proposed. |

## The problem, and why it is hard

A Brazilian marketplace books an order in USD on the day it is placed. The acquirer pays it out in BRL, after taking a fee that depends on the card brand, in up to 24 monthly instalments. Each instalment lands in a daily payout along with hundreds of others. The processor's descriptor is 22 characters long, something like `CARTAO 3/10 SAO JOSE D`. The order ID is gone.

So for every settlement line, the matcher has to undo four kinds of drift:

| Drift | Where it comes from | Size in this data |
|---|---|---|
| FX | the ledger uses the previous business day's PTAX; the matcher assumes the same day's PTAX | ±2% typical, up to ±5% |
| Fees | MDR by card brand. The matcher doesn't know the brand, only the public average | 2.1% to 3.0% (p05 to p95) |
| Timing | instalment k settles at approved + 30k days, moved to a business day; boleto settles D+1 | 1 to 720 days |
| Text | city cut to fit in 22 characters, accents removed | `SAO JOSE D` matches 4 cities |

On top of that is the structure. One order can have several items, sellers and payments (card plus voucher, or two cards). So one payout covers many ledger items, and one order gets split across many payouts. And 1,806 settlement records have no order at all. These are real orphans: the order was cancelled after the payment went through.

The amount on its own tells you very little. A rules engine that picks the *closest* ledger amount within ±5% in the date window gets only 1.0% of matches right, because a 12 day window has thousands of orders in it. If it accepts only a *unique* hit within ±0.5%, it matches 5% of records at 3% precision. Tolerances don't get you anywhere here. You need a model that ranks candidates and gives a probability you can rely on.

## Data

Nobody publishes real ledgers paired with real payouts and labelled matches. Every acquirer keeps that confidential. I didn't want to fake it with a random generator. Instead, Tally starts from a real transactional dataset that has a real join key, and builds the processor's side from it using fixed rules and real published rates:

- **Olist Brazilian ecommerce dataset** (99,441 orders, CC BY NC SA 4.0): orders, items, payments, instalment counts and customer cities.
- **Banco Central do Brasil PTAX**: the daily USD/BRL rate from 2016 to 2021. Its dates also serve as the business day calendar.
- **BCB DESCONTODA**: the average merchant fee by quarter, brand, card function and instalment bucket, with transaction counts. Each payment's brand is drawn by hash, in proportion to those counts.
- **Berka PKDD'99**, a Czech bank. I use it as a control, because statements and ledger agree exactly there. A good matcher should be confident on it, and this one is: 100% auto matched at 99.93% precision.

Ground truth is the Olist `order_id`, and the matcher never sees it. On the ledger side it only sees a hashed `SO` reference. [docs/DATA.md](docs/DATA.md) has every rule used to build the data, the audit numbers behind each rule, and where the rules fall short. The contract tests in [tests/test_derive.py](tests/test_derive.py) check that no key leaks, that instalments add up to the payment, and that payouts tie out to the cent.

## How it works

**Blocking.** For each record, the candidates are orders booked between anchor − 12 days and the anchor, on the same rail, with an implied amount ratio ρ between 0.90 and 1.20 (a bit wider for orders paid in parts). The anchor is the settle date minus 30k days for instalment k. Each record keeps at most 40 candidates, sorted by a cheap prior: |log ρ|, a penalty for a city prefix mismatch, and a penalty when the instalment count doesn't fit. After blocking, the true order is still in the list for **99.84%** of test records. The 0.16% that drop out end up in reject or review. They don't turn into silent errors.

**Stage 1, the pair ranker.** Gradient boosted trees over 19 features of each (record, order) pair. These include log ρ, the lag, whether the instalment count fits, the city prefix, fuzzy city similarity, truncation, the size of the candidate set and the amount rank. It is trained with GroupKFold by payment, so stage 2 is trained on out of fold stage 1 scores.

**Stage 2, the decision model.** Routing is a decision about the match we actually propose, not about one pair in isolation. So stage 2 predicts p = P(the top candidate is correct). It looks at the top score, the second best score, the gap between them, the top score's share of the total, and how many candidates are close. A separate model predicts q = P(this record has any match at all), with q ≥ p. These are two different questions, and the reject decision needs q (see below).

**Calibration.** I compared identity, Platt and isotonic by log loss on one half of the calibration split, grouped by payment. Isotonic won. Then comes the one to one rule: a ledger slot (order, rail, instalment k) can be settled only once. When a record loses its slot to another record with higher p, it gets its own isotonic map. That matters because such a record's top candidate is right only 31% of the time, while its p before assignment was 0.68. In an earlier version I applied the slot rule after calibration and left it out of the probability. That was the biggest single cause of miscalibration.

**Streaming evaluation.** The test period is replayed one payout at a time, in settlement order, the way production would see it. A slot counts as taken only if an earlier decision took it. An auto match takes the slot it claimed. A review takes the true slot, since the analyst finds it. A reject takes nothing. Each policy in the results is replayed on its own, because routing changes which slots are free for later payouts. The demo service follows the same rule.

## The threshold math

Let p be the calibrated probability that the proposed match is right, q the probability that some match exists, and a the amount in USD. Each action has an expected cost:

```
E[auto]   = (1 − p) · C_wrong(a)          C_wrong(a) = c₀ + λ·a     (default $40 + 2% of amount)
E[review] = C_review                                                (default $3)
E[reject] = q · C_miss                                              (default $9: a true match sits unreconciled)
```

Take the smallest. Setting them equal gives the cut points:

```
auto   if  p ≥ t_auto(a)  = 1 − C_review / C_wrong(a)
reject if  q ≤ t_reject   = C_review / C_miss
```

At the median amount of $7.52, C_wrong is $40.15. So **t_auto = 1 − 3/40.15 = 0.925** and **t_reject = 3/9 = 0.333**. For a $500 record, C_wrong is $50 and t_auto is 0.94. More money at risk means a higher bar. If C_review > C_wrong·C_miss / (C_wrong + C_miss), the review band disappears and the choice is only auto or reject, at t_direct = C_wrong / (C_wrong + C_miss). [routing.py](src/tally/routing.py) handles that case and [tests/test_routing.py](tests/test_routing.py) tests it.

I checked the math in two ways:

1. **Against brute force.** A search over every (t_auto, t_reject) pair on the calibration split finds 0.917 / 0.598, close to the formula. On test the two cost $0.2409 and $0.2414.
2. **Without calibration.** The same rule on raw stage 2 scores costs $0.3285, which is 36% more, with 429 wrong auto matches instead of 244. Using p instead of q for the reject decision costs $0.323 and rejects 1,356 records that had a true match.

![cost vs threshold](reports/cost_vs_threshold.png)

### What happens when a mistake costs more

| C_wrong fixed | t_auto at median | from cost model, $/record | hardcoded 0.9, $/record |
|---|---|---|---|
| $10 | 0.704 | 0.118 (0.107 to 0.128) | 0.237 |
| $20 | 0.851 | 0.182 | 0.272 |
| $40 | 0.925 | 0.241 | 0.343 |
| $80 | 0.963 | 0.312 | 0.485 |
| $160 | 0.981 | 0.416 | 0.769 |
| $320 | 0.991 | 0.482 (0.428 to 0.540) | 1.336 (1.156 to 1.565) |

The confidence intervals don't overlap anywhere in this range. A hardcoded 0.9 is cheap only when your costs happen to work out close to 0.9.

![sensitivity](reports/sensitivity.png)

## Calibration results (test)

| Score | ECE, equal width bins | ECE, equal mass bins | Brier |
|---|---|---|---|
| stage 1 top probability | 0.0584 | 0.0597 | 0.0516 |
| stage 2 raw | 0.0102 | 0.0032 | 0.0152 |
| stage 2 + isotonic | 0.0022 | 0.0013 | 0.0131 |
| **final, after slot assignment** | **0.0022** | **0.0009** | **0.0087** |

The match exists score q has ECE 0.0013. All the intervals come from a cluster bootstrap that resamples whole payments. The instalments of one payment aren't independent, and resampling single rows would make the intervals look tighter than they really are.

![reliability](reports/reliability.png)

### Where calibration is still off

Most records sit at p ≈ 0.998, and they dominate ECE. That hides the tail, which is where the money goes. [scripts/tail_monitor.py](scripts/tail_monitor.py) compares the wrong auto matches we saw with the number the model expected:

- Across all records, 244 seen against 191 expected (O/E 1.28, CI 1.03 to 1.52). The auto band is a little overconfident.
- It isn't even across instalments. O/E is 2.15 for k = 1 and 0.47 for k ≥ 7. Single instalment payments have no "k/n" in the descriptor, so they collide more.
- I tried separate isotonic maps per segment on the calibration split. They did worse on test (O/E 1.90, cost $0.248), because the high k segments are too small for isotonic regression. So I kept the single global map.
- Scaling (1 − p) up by the observed 1.28 would have saved only $0.0016 per record, because most errors sit well above t_auto. In production I would track this ratio on a dashboard, fed by an audit sample of auto matches.

## The service and the demo

```bash
make setup            # uv sync
make data build eval  # fetch raw data (about 190 MB), derive, train and evaluate
uv run tally serve --demo --port 8765
```

http://localhost:8765 is the case study: the problem, the data, the matcher, the threshold derivation with a live calculator, the evaluation and the results. Every number on it comes from `reports/report.json` or the running service. The "Try it" panel sends a real test period record to `POST /v1/reconcile` and shows the decision and the live `/metrics`.

The ops console is at http://localhost:8765/console. It looks like the case study and works like the internal tool an ops team would use. It has four pages.

**Review queue.** Test period payouts are listed on the left. Opening one replays it against the ledger as production would have had it that day, and you land on **Needs review**, least certain first. Click a record, or use `j` and `k`, to open its panel. The panel shows the top five candidate orders with lag, amount ratio, share of the pair score and whether each instalment slot is still free. It also has the settlement line next to the proposed order, p and q, the expected cost of each action with the numbers filled in, the balanced journal entry for auto matches, and the record's history from the journal.

From there the analyst can accept the proposal (`a`), pick another candidate, or mark it as no match (`x`), with a note if needed. The console calls the service, which takes the slot and writes the answer to the journal. Then the queue moves to the next open record and the payout's progress updates. You can't accept a slot that is already settled. The button is disabled, and the service returns 409 if someone calls it directly. Resolutions are stored in the service, so they are still there after a page reload. Ground truth can be switched off.

**Policy.** The four costs, the derivation with live numbers, the threshold curve by amount, and how many records in the open payout would change bucket. Changes here only reroute in the browser.

**Evaluation.** The full report: headline figures, reliability diagrams for the whole range and above 0.9, the tail check by instalment, every policy with its interval, the cost sensitivity and the baselines.

**Journal.** The decision log, newest first. You can filter by model or analyst and by record, and open any row to see what was stored. The totals at the top cover decisions, resolutions, slots taken, replays served and batch time.

The API, in [service.py](src/tally/service.py):

| Endpoint | |
|---|---|
| `POST /v1/reconcile` | scores and routes a batch. Each decision goes into a SQLite journal that is only ever appended to, keyed on (record, input hash, model fingerprint). Sending the same record again returns the stored answer, so nothing gets booked twice |
| `POST /v1/candidates?k=5` | the top k orders for one record by pair score, with the features an analyst looks at and whether each slot is free. Changes nothing |
| `POST /v1/resolutions/{record_id}` | an analyst's answer: the order or no match, a note, and what the model had said. It takes the ledger slot. A second claim on the same slot, or a second answer for the same record, gets 409. A correction goes in as a new entry; old entries are never edited |
| `GET /v1/journal` | the decision log, newest first. Filters: `record_id`, `kind=model\|human`, and `before` for paging |
| `GET /v1/policy` | the current costs, cut points and formulas |
| `GET /metrics` | counters in Prometheus format: decisions by bucket, resolutions, replays, batches and batch time |

The demo adds some `/demo/*` routes that only the two pages use: the payout list, a payout replay, candidates and resolutions as of the day the payout arrived, and the report. One detail here. In the replay, the slots settled by earlier payouts come from the evaluation harness, and they are never written to the service's own slot table. So the demo's resolve route checks them first, and then calls the same `Engine.resolve` that `/v1/resolutions` uses.

## Limits

- **The processor's side is built, not observed.** The fee by brand, the 30 day instalment schedule and the 22 character descriptor are realistic and sourced, but they are still rules. A real acquirer feed also has chargebacks, reversals, anticipation (early payout at a discount) and fee renegotiations. None of that is modelled. The model learns the drift these rules produce. On a real feed the stage 1 features should carry over, but the weights would have to be retrained.
- **The costs are assumptions.** $3 per review, $40 + 2% per wrong match and $9 per missed match are reasonable guesses, not measured values. That is exactly why the threshold is a function of the costs, and why the sensitivity table is there.
- **Payout tie out is 162 of 411.** A payout counts as explained only when every record in it is a correct auto match, and a single review in 300 records is enough to break that. The per record numbers are the ones to go by.
- **Only one merchant.** An acquirer with many merchants would join on merchant ID first. That makes blocking easier.

## Layout

```
src/tally/
  reference.py     PTAX rates, business day calendar, MDR table
  derive.py        ledger and settlement feed from the raw Olist/BCB files
  matcher_ctx.py   what the matcher is allowed to know about the ledger
  candidates.py    blocking and pair features
  model.py         stage 1 ranker, stage 2 decision model, match exists model
  calibration.py   Platt, isotonic, slot assignment map, ECE/MCE/Brier, cluster bootstrap
  routing.py       cost model, thresholds from the formula, threshold sweep, realised cost
  allocate.py      journal entry, split pro rata in integer cents
  harness.py       full evaluation with streaming replay
  service.py       FastAPI service, decision journal, slot table
  demo.py          demo routes: payout replay, candidates and resolutions as of that day
  static/          case study (site.html) and ops console (index.html)
scripts/           data fetch, audits, diagnostics, plots, tail monitor
tests/             data contracts, routing math, money and allocation, service, demo slot guard
docs/DATA.md       where each source comes from and every derivation rule
docs/screenshots/  the images in this README
```
