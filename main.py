"""Breadth-scaled washout rider for the solana-bars-1h replay harness.

Causal target-weight strategy, built for the unseen 72-hour forward window:
- Per-symbol score: multi-horizon momentum (1/3/6/12/24h) damped in a 12h
  downtrend, plus a washout term that pays for buying a symbol more than 4%
  below its 25h high only once the last hour has stopped falling.
- Scores are volatility-normalized; the top 5 positive-ish symbols share a
  gross exposure that scales with market breadth (fraction of symbols with a
  positive score), so the bot is mostly cash in a broad decline and deployed
  in a broad advance. Each name is capped at 24% (under the 25% harness cap).
- Rebalancing uses an 11% drift band to keep fee drag (10bps + 5bps slippage
  per fill) small relative to the hourly signal.
- Hard drawdown brake: at 10% equity drawdown from the running peak the bot
  flattens everything and stands down for 9 bars, far inside the 25%
  guardrail, then re-enters only through the same score gate.
Deterministic: no clock, no randomness, no network, standard library only.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Score weights per horizon (hours), washout and sizing constants.
W = ((1, 1.5), (3, 1.5), (6, 1.5), (12, 0.5), (24, 0.3))
DIP = 7.0            # washout score per unit of drawdown past DIP_MIN
DIP_MIN = 0.04       # washout must exceed 4% from the 25h high
DOWN_MULT = 0.15     # momentum damping while the 12h trend is down
VOL_FLOOR = 0.01     # hourly vol floor for score normalization
GROSS = 0.70         # gross exposure at full breadth
TOPN = 5
MINSCORE = -0.5
TEMP = 0.05          # softmax temperature over scores
BAND = 0.11          # rebalance drift band (fraction of equity)
CAP = 0.24           # per-symbol target cap, under the 25% harness cap
BRAKE = 0.10         # flatten at 10% drawdown from peak
COOLDOWN = 9         # bars to stand down after the brake fires
MAX_SLIP_BPS = 300   # fills are next-open; refuse a gap beyond 3%
MIN_BUY = 5_000_000  # 5 USDC in quote units, above the 1 USDC minimum notional


class Rider:
    def __init__(self):
        self.hist = {}       # symbol -> [close, ...] as floats (ratios only)
        self.peak = None     # running equity peak in quote units
        self.brake_until = -1

    def _score(self, h):
        if len(h) < 3:
            return -9.0

        def ret(n):
            return h[-1] / h[-1 - n] - 1.0 if len(h) > n else h[-1] / h[0] - 1.0

        mom = sum(w * ret(n) for n, w in W)
        if ret(12) <= 0:
            mom *= DOWN_MULT
        wash = h[-1] / max(h[-25:]) - 1.0
        dip = DIP * max(0.0, -wash - DIP_MIN) if ret(1) > 0.0 else 0.0
        rets = [math.log(h[j] / h[j - 1]) for j in range(max(1, len(h) - 12), len(h))]
        vol = math.sqrt(sum(x * x for x in rets) / len(rets)) if rets else VOL_FLOOR
        return (mom + dip) / max(vol, VOL_FLOOR)

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            self.hist.setdefault(bar["symbol"], []).append(float(bar["c"]))
        if state.warming_up:
            return []
        equity = state.equity
        if self.peak is None or equity > self.peak:
            self.peak = equity
        dd = 1.0 - equity / self.peak if self.peak else 0.0
        seq = state.seq

        if dd > BRAKE and self.brake_until < seq:
            self.brake_until = seq + COOLDOWN
            return [
                {"side": "sell", "symbol": s, "qty": h.qty, "max_slippage_bps": 10000}
                for s, h in sorted(state.positions.items()) if h.qty > 0
            ]
        if seq < self.brake_until:
            return []

        symbols = [s["symbol"] for s in state.hello["symbols"] if s["symbol"] in self.hist]
        if not symbols or equity <= 0:
            return []
        scores = {s: self._score(self.hist[s]) for s in symbols}
        breadth = sum(1 for s in symbols if scores[s] > 0) / len(symbols)
        gross = GROSS * breadth
        if dd > BRAKE * 0.6:
            gross *= 0.5

        ranked = sorted(symbols, key=lambda s: -scores[s])
        chosen = [s for s in ranked[:TOPN] if scores[s] > MINSCORE]
        targets = {s: 0.0 for s in symbols}
        if chosen and gross > 0:
            wts = {s: math.exp(TEMP * scores[s]) for s in chosen}
            tot = sum(wts.values())
            for s in chosen:
                targets[s] = min(CAP, gross * wts[s] / tot)
            excess = gross - sum(targets.values())
            for s in chosen:
                if excess <= 0:
                    break
                add = min(CAP - targets[s], excess)
                targets[s] += add
                excess -= add

        orders = []
        buy_budget = state.cash  # sell proceeds cannot fund same-reply buys
        for s in symbols:
            held = state.positions.get(s)
            cur_val = state.value(s, held.qty) if held else 0
            cur = cur_val / equity
            tgt = targets[s]
            if cur - tgt > BAND and held and held.qty > 0:
                frac = min(1.0, (cur - tgt) / cur)
                qty = int(held.qty * frac)
                if qty > 0:
                    orders.append({"side": "sell", "symbol": s, "qty": qty,
                                   "max_slippage_bps": MAX_SLIP_BPS})
            elif tgt - cur > BAND:
                amt = int(min((tgt - cur) * equity, buy_budget))
                room = state.weight_room(s)
                amt = min(amt, room)
                if amt >= MIN_BUY:
                    orders.append({"side": "buy", "symbol": s,
                                   "notional_quote_units": amt,
                                   "max_slippage_bps": MAX_SLIP_BPS})
                    buy_budget -= amt
        return orders[: state.hello["caps"]["max_orders_per_bar"]]


_rider = Rider()
makefun_bars.run(_rider.on_batch)
