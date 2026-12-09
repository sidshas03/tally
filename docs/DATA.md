# Data: what is real, what is built, and why

Nobody publishes real ledger entries paired with real processor payouts and
labelled matches. Every acquirer and every merchant keeps that data to
themselves. I didn't want to cover that gap with a random generator. So Tally
starts from a real transactional dataset, where the true links come from a real
key, and then builds the processor's side using fixed rules and real published
rates. Each of those rules is listed below.

## Sources

| Source | What we use | Licence | Fetched from |
|---|---|---|---|
| Olist Brazilian E Commerce (99,441 orders, Sep 2016 to Oct 2018) | orders, items, payments, customers, sellers, products | CC BY NC SA 4.0 | Kaggle `olistbr/brazilian-ecommerce` |
| BCB PTAX USD/BRL, 2016 to 2021 (1,505 business days) | daily sell rate, which also gives the business day calendar | public | `olinda.bcb.gov.br` PTAX service |
| BCB DESCONTODA (merchant discount rate) | average MDR by quarter, brand, card function, capture channel and instalment bucket, with transaction counts | public | `olinda.bcb.gov.br` MPV_DadosAbertos |
| Berka / PKDD'99 Czech bank | sanity check only (see below) | research use | original `data_berka.zip`, via web.archive.org |

Checksums for every raw file are in `data/SHA256SUMS`.

## What the audits showed

Before writing any rules I looked at the raw data. These findings decided the design.

* Olist payment totals equal item price plus freight **exactly, in 99.4% of
  orders**. The other 0.6% (576 orders) differ because of instalment interest
  or vouchers, anywhere from -29% to +41%. So Olist by itself has very little
  drift in the *amount*. In this project the amount drift comes from real fees
  and real FX, described below.
* The timing drift is real. Approval comes 0.3 hours after purchase at the
  median, 35 hours at p90 and 90 hours at p99, mostly for boleto.
* Many to one is real too. 9.9% of orders have more than one item, 1.3% have
  more than one seller, and 3% have more than one payment (card plus voucher,
  or two cards). 67% of card payments are split into 2 to 24 instalments.
* Prices collide. Inside the blocking window, the true order's amount rank
  among the candidates has a median of 3. That means two or more other orders
  are at least as close in amount. Most of the real ambiguity comes from here.
* 775 orders have payments but no items. Their settlement records have nothing
  to match on the ledger side. That gives 1,806 real orphans, and the right
  answer for them is reject.
* In Berka, standing order remittances match their order **100% exactly** on
  amount, and no account has more than 5 standing orders. It can't test drift
  or ambiguity, so I don't use it as a benchmark.

## The ledger (merchant's books, USD as functional currency)

* One line per real order item: `price + freight_value`.
* One negative line per real voucher redemption.
* Converted at the PTAX sell rate of the business day **before** the purchase
  date, which is a common booking convention. The matcher assumes the
  **same day** rate. So a small FX difference is left over, the kind you get
  when you don't know exactly which rate the other side used.
* Order header: customer city and state, payment methods at checkout, maximum
  instalments and number of payments. All of this is the merchant's own
  checkout data.

## The settlement feed (acquirer, BRL)

| Rail | Records | Settlement date | Fee |
|---|---|---|---|
| Credit card | one per instalment k of n | first business day on or after approved + 30*k days | BCB MDR for a brand drawn from BCB's real brand mix for that quarter and instalment bucket |
| Debit card | one | first business day on or after approved + 1 day | BCB debit MDR, brand drawn the same way |
| Boleto | one | first business day on or after approved + 1 day | none (BCB publishes no boleto fee, and I didn't make one up) |
| Voucher | none | internal | none |

* Instalment amounts are split so the parts add up exactly. Any remainder goes
  on instalment 1.
* The brand is picked using a hash of the payment id as the seed, so every
  build gives the same bytes. The matcher only knows the average fee across
  brands. The gap between brands (1.97% to 2.75% for single payment online
  credit in 2017Q2) is real amount drift that the matcher has to deal with.
* Records carry only the net BRL amount (no gross, no fee), instalment k/n, the
  rail, and a 22 character text field: rail, k/n and the payer's city, in
  upper case, with accents removed, and cut off at 22 characters. That cut is
  the noise.
* Records are grouped into payouts by (settlement date, rail). That gives 1,148
  payouts, with a median of 78 records each. This is the many to one link from
  payout to ledger.
* The merchant's order reference is **never** written to the feed. The truth is
  kept in `truth.parquet`, and only the evaluation reads it.

## What this does not cover

* Refunds and chargebacks. Olist has a cancellation status but no refund
  events, so these aren't modelled.
* Early payout by the acquirer (antecipação), and netting payouts across
  merchants.
* The real descriptor noise of any particular acquirer. Ours is only
  truncation.
* A real brand for each card. The brand is a seeded draw from the real mix.
