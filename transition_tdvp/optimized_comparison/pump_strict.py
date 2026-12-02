"""Small connected-pump certificate controls. No independent physical trajectory is retained."""

import argparse, csv, gzip, json
from dataclasses import asdict
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..coherent import make_fermion
from ..root_only_certified.certificate import (
    CertificateState,
    dense_interval,
    native_witness,
)
from ..root_only_certified.local_telescope import interval
from .pump import Settings, evolve
from .pump_runs import OUT, TIMES, assess


class Ledger:
    def __init__(self, n, target, policy, work):
        self.model = make_fermion(n)
        self.target = target
        self.policy = policy
        self.work = work
        self.ledger = CertificateState()
        self.absolute = 0.0
        self.signed = 0.0
        self.factor = tn.vacuum(n) if policy != "absent" else None
        self.rows = []

    def propose(self, t, x, tnew, y, kind, stages):
        if abs(t - self.ledger.time) > 1e-12:
            raise ValueError("stale certificate proposal")
        tick = perf_counter()
        a, b = matrix(x), matrix(y)
        local = interval(a, b, tnew - t, self.model.rhs)
        poly = dense_interval(
            a,
            b,
            tnew - t,
            self.model.rhs,
            methods=("hermite",),
            product=False,
            subdivide=0,
        )
        inc = min(local["density"], poly["density_bound"])
        absolute = self.absolute + local["absolute_cp"]
        factor = self.factor
        fit = 0
        witness_seconds = 0.0
        if self.policy == "absent":
            neg = float(
                np.linalg.norm(np.minimum(np.linalg.eigvalsh((b + b.conj().T) / 2), 0))
            )
        else:
            start = perf_counter()
            discrepancy = native_witness(y, factor, work=self.work)
            if (
                self.policy == "active"
                or kind == "opening"
                or 2 * discrepancy > max(0.0, self.target - absolute)
            ):
                # Finite-chart fit to this numerical endpoint, also supplying
                # the opening's newly occupied directions. It never changes y.
                w, u = np.linalg.eigh((b + b.conj().T) / 2)
                factor = matrix_to_mpo(
                    (u * np.sqrt(np.maximum(w, 0))) @ u.conj().T,
                    self.model.n,
                    self.work,
                )
                discrepancy = native_witness(y, factor, work=self.work)
                fit = 1
            neg = discrepancy
            witness_seconds = perf_counter() - start
        candidate = self.ledger.propose(tnew, inc, negative=neg)
        bound = min(candidate.cp_bound, absolute + 2 * neg)
        accepted = bool(bound <= self.target)
        self.rows.append(
            dict(
                kind=kind,
                t0=t,
                t1=tnew,
                accepted=accepted,
                prior_density=self.ledger.density,
                prior_absolute=self.absolute,
                increment=inc,
                endpoint_bound=bound,
                negative_upper=neg,
                witness_fit=fit,
                witness_bond=factor.bond_dimension() if factor is not None else 0,
                witness_seconds=witness_seconds,
                telescope_abs=local["absolute_cp"],
                density_bound=poly["density_bound"],
                channel_density=local["density"],
                force_stages=len(stages),
                stage_seconds=sum(v["stage_seconds"] for v in stages),
                seconds=perf_counter() - tick,
            )
        )
        if accepted:
            self.ledger, self.absolute, self.signed, self.factor = (
                candidate,
                absolute,
                bound,
                factor,
            )
        return accepted


def run(arm, target, policy, n=4, stop=2.0, mesh=0.055, rtol=0.0001, relative=0.22):
    c = Settings(
        arm=arm,
        n=n,
        cap=4 ** (n // 2),
        work=4 ** (n // 2),
        stop=stop,
        mesh=mesh,
        iterations=4,
        rtol=rtol,
        relative=relative,
        chart="split" if n >= 6 or mesh < 0.03 else "auto",
        full_source=True,
        budget=85.0,
    )
    ledger = Ledger(n, target, policy, c.work)
    start = perf_counter()
    failure = None
    frozen = []
    try:
        for t, x, receipt in evolve(c, TIMES, ledger):
            frozen.append((t, x, ledger.signed))
    except (ArithmeticError, TimeoutError) as exc:
        failure = str(exc)
    elapsed = perf_counter() - start
    scores = [
        dict(t=t, error=assess(t, x, False)["upper"], cert=cert)
        for t, x, cert in frozen
    ]
    if any(v["error"] > v["cert"] + 1e-7 for v in scores):
        raise ArithmeticError("certificate did not cover actual root")
    rejected = [v for v in ledger.rows if not v["accepted"]]
    result = dict(
        arm=arm,
        n=n,
        target=target,
        policy=policy,
        mesh=mesh,
        stop=stop,
        reached=ledger.ledger.time,
        completed=ledger.ledger.time == stop,
        signed_peak=max(v["error"] for v in scores),
        certificate_peak=max(v["cert"] for v in scores),
        attempted=len(ledger.rows),
        rejected=len(rejected),
        witness_fits=sum(v["witness_fit"] for v in ledger.rows),
        witness_seconds=sum(v["witness_seconds"] for v in ledger.rows),
        certificate_seconds=sum(v["seconds"] for v in ledger.rows),
        rejected_stage_seconds=sum(v["stage_seconds"] for v in rejected),
        elapsed=elapsed,
        reason=failure,
    )
    with gzip.open(
        OUT
        / (
            f"strict-{arm}-{n}-{stop:g}-{target:g}-{policy}-{mesh:g}"
            + (
                f"-rtol{rtol:g}-rel{relative:g}"
                if rtol != 0.0001 or relative != 0.22
                else ""
            )
            + ".strict.gz"
        ),
        "wt",
    ) as f:
        json.dump(
            dict(
                summary=result,
                settings=asdict(c),
                attempts=ledger.rows,
                accepted=scores,
            ),
            f,
        )
    print(result, flush=True)
    return result


def tables():
    rows = []
    for f in sorted(OUT.glob("*.strict.gz")):
        with gzip.open(f, "rt") as stream:
            rows.append(json.load(stream)["summary"])
    with (OUT / "strict.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", default="S-PCG")
    p.add_argument("--target", type=float, default=0.001)
    p.add_argument("--policy", choices=("absent", "active", "lazy"), default="absent")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--stop", type=float, default=2.0)
    p.add_argument("--mesh", type=float, default=0.055)
    p.add_argument("--rtol", type=float, default=0.0001)
    p.add_argument("--relative", type=float, default=0.22)
    p.add_argument("--tables", action="store_true")
    args = vars(p.parse_args())
    if args.pop("tables"):
        tables()
    else:
        run(**args)
