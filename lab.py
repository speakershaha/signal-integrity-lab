"""Reproduce the synthetic comparison or inspect a single echo pair."""

import argparse
from dataclasses import dataclass, field
from itertools import product
from statistics import mean

import numpy as np

from locator import locate

SEED = 93202
SCENARIOS = ("single", "weak", "empty", "no_ref", "close", "far")
METHODS = ("ratio", "residual")


def echo(f, delay_ps):
    return np.exp(-2j * np.pi * f * delay_ps / 1000)


def example(band=5, gap=0, fault="none"):
    """Noise-free example. A gap of zero disables the second echo."""
    f = np.arange(1, band * 100 + 1) / 100
    ref = 0.35 * echo(f, 400)
    response = 0.06 * echo(f, 1700)
    if gap:
        response += 0.05 * echo(f, 1700 + gap)
    if fault == "nan":
        response[10] = np.nan
    elif fault == "grid":
        f[10] = f[9]
    elif fault != "none":
        raise ValueError("unknown fault")
    return f, ref, response


def records():
    """One realization per trial, shared by both rules. Order is part of the seed."""
    rng = np.random.default_rng(SEED)
    for band, kind, index in product((2, 5), SCENARIOS, range(40)):
        f = np.arange(1, band * 100 + 1) / 100
        plane = rng.uniform(250, 550)
        delay = rng.uniform(850, 2300)
        sign = rng.choice([-1, 1])

        def noise():
            return 0.025 * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))

        ref = (0 if kind == "no_ref" else 0.35) * echo(f, plane) + noise()
        amp = {"weak": 0.006, "empty": 0}.get(kind, 0.06)
        response = sign * amp * echo(f, plane + delay) + noise()
        if kind in ("close", "far"):
            gap = (0.32 if kind == "close" else 1.6) * 1000 / band
            response += sign * 0.05 * echo(f, plane + delay + gap)
        target = delay if kind in ("single", "weak") else None
        yield (band, kind, index), target, (f, ref, response)


@dataclass
class Score:
    hits: int = 0
    wrong: int = 0
    rejected: int = 0
    false: int = 0
    withheld: int = 0
    errors: list[float] = field(default_factory=list)

    def add(self, target, decision):
        if decision.status == "invalid_input":
            raise ValueError("invalid synthetic record")
        delay = decision.delay_ps
        if target is None:
            if delay is None:
                self.withheld += 1
            else:
                self.false += 1
        elif delay is None:
            self.rejected += 1
        else:
            error = abs(delay - target)
            self.errors.append(error)
            if error <= 25:
                self.hits += 1
            else:
                self.wrong += 1

    @property
    def cost(self):
        return self.rejected + 5 * (self.wrong + self.false)

    @property
    def mae(self):
        return mean(self.errors)


def compare():
    scores = {m: {k: Score() for k in (*SCENARIOS, "all")} for m in METHODS}
    for (_, kind, _), target, signals in records():
        for method in METHODS:
            decision = locate(*signals, method)
            scores[method]["all"].add(target, decision)
            scores[method][kind].add(target, decision)
    return scores


def summary():
    scores = compare()
    print(f"Paired synthetic regression | seed {SEED} | 160 positive, 320 negative")
    print("rule       hit  wrong  reject  false  withheld  accepted MAE (ps)  cost")
    for method, stats in scores.items():
        s = stats["all"]
        print(f"{method:9} {s.hits:4} {s.wrong:6} {s.rejected:7} {s.false:6}"
              f" {s.withheld:9} {s.mae:18.3f} {s.cost:5}")
    print("False reports per 80 trials                  ratio  residual")
    for kind in ("empty", "no_ref", "close", "far"):
        print(f"{kind:43} {scores['ratio'][kind].false:5} {scores['residual'][kind].false:9}")
    print("35 ps counterexample at 5 GHz:", locate(*example(5, 35)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    demo = parser.add_subparsers(dest="command").add_parser("demo")
    demo.add_argument("--band", type=int, choices=(2, 5), default=5)
    demo.add_argument("--gap", type=int, default=0, help="0 to 320 ps, 0 disables echo two")
    demo.add_argument("--fault", choices=("none", "nan", "grid"), default="none")
    demo.add_argument("--method", choices=METHODS, default="residual")
    args = parser.parse_args()
    if args.command is None:
        summary()
        return 0
    if not 0 <= args.gap <= 320:
        parser.error("gap must be in [0, 320] ps")
    result = locate(*example(args.band, args.gap, args.fault), args.method)
    print(result)
    if result.status == "invalid_input":
        return 2
    if result.status != "report":
        return 3
    if args.gap:
        print("Known failure: two echoes produced one reported delay.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
