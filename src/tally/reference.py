"""Real reference data from Banco Central do Brasil (BCB).

* PTAX USD/BRL daily rates. PTAX is published only on Brazilian business days,
  so the set of PTAX dates is also the business-day calendar we use.
* DESCONTODA: average merchant discount rate (MDR) by quarter, card brand,
  card function, capture channel and instalment bucket.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ONLINE = "Não presencial (online)"


def instalment_bucket(n: int) -> str:
    if n <= 1:
        return "1 parcela"
    if n <= 3:
        return "2 e 3 parcelas"
    if n <= 6:
        return "4 a 6 parcelas"
    return "7 ou + parcelas"


def quarter_key(ts: pd.Timestamp) -> int:
    return ts.year * 10 + (ts.month - 1) // 3 + 1


@dataclass
class Ptax:
    dates: np.ndarray  # datetime64[D], sorted business days
    sell: np.ndarray   # BRL per USD (cotacaoVenda)

    @classmethod
    def load(cls, path: Path) -> "Ptax":
        v = json.loads(Path(path).read_text())["value"]
        df = pd.DataFrame(v)
        df["d"] = pd.to_datetime(df["dataHoraCotacao"]).dt.normalize()
        df = df.groupby("d", as_index=False)["cotacaoVenda"].last().sort_values("d")
        return cls(df["d"].values.astype("datetime64[D]"), df["cotacaoVenda"].to_numpy(float))

    def _idx_on_or_before(self, d) -> np.ndarray:
        d = np.asarray(d, dtype="datetime64[D]")
        i = np.searchsorted(self.dates, d, side="right") - 1
        if np.any(i < 0):
            raise ValueError("date before PTAX coverage")
        return i

    def rate_on_or_before(self, d) -> np.ndarray:
        return self.sell[self._idx_on_or_before(d)]

    def rate_prev_business_day(self, d) -> np.ndarray:
        """Rate of the last business day strictly before d."""
        d = np.asarray(d, dtype="datetime64[D]")
        i = np.searchsorted(self.dates, d, side="left") - 1
        return self.sell[i]

    def next_business_day(self, d) -> np.ndarray:
        """First business day on or after d."""
        d = np.asarray(d, dtype="datetime64[D]")
        i = np.searchsorted(self.dates, d, side="left")
        if np.any(i >= len(self.dates)):
            raise ValueError("date after PTAX coverage")
        return self.dates[i]


class MdrTable:
    """BCB average MDR. rate() is the brand-mix weighted average the matcher
    can know; brand_rates() is the per-brand table used to derive actual fees."""

    def __init__(self, path: Path):
        df = pd.DataFrame(json.loads(Path(path).read_text())["value"])
        df = df[(df.formacaptura == ONLINE) & (df.qtdDesconto > 0)]
        self.df = df[["trimestre", "bandeira", "funcaoCartao", "numeroparcelas",
                      "qtdDesconto", "txMediaDesconto"]].copy()
        self._cache: dict = {}

    def brand_rates(self, quarter: int, function: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        """(rates_percent, count_weights) for the cell, falling back to 1 parcela."""
        key = (quarter, function, instalment_bucket(n))
        if key not in self._cache:
            s = self.df[(self.df.trimestre == quarter) & (self.df.funcaoCartao == function)
                        & (self.df.numeroparcelas == key[2])]
            if s.empty:
                s = self.df[(self.df.trimestre == quarter) & (self.df.funcaoCartao == function)
                            & (self.df.numeroparcelas == "1 parcela")]
            if s.empty:
                raise KeyError(key)
            s = s.sort_values("bandeira")
            w = s.qtdDesconto.to_numpy(float)
            self._cache[key] = (s.txMediaDesconto.to_numpy(float), w / w.sum())
        return self._cache[key]

    def rate(self, quarter: int, function: str, n: int) -> float:
        r, w = self.brand_rates(quarter, function, n)
        return float((r * w).sum())
