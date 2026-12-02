"""Independent signed, information and rational-certificate audits of archived numerical ring roots."""

import csv
from fractions import Fraction as F
from math import ceil
import gzip
import json
from time import perf_counter
import numpy as np
from ..root_only_certified import rational_ring as rat
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from ..swssb import swssb_observables
from ..adaptive_stabilized.scan_tdvp import parity_round
from .ring_runs import OUT as RING


def table(name, rows):
    if not rows:
        return
    with (RING.parent / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def certificates(path, cfg, all_times, saved):
    n = cfg["n"]
    N = 1 << (n - 1)
    G, gd = rat.generator(n, F(str(cfg["alpha"])))
    old = od = None
    result = []
    t = 0
    for i, now in enumerate(all_times):
        start = perf_counter()
        v, d = rat.amplitudes(fetch(saved, i, n))
        if not i:
            density = sum(abs(F(a * a, d * d) - F(1, N)) for a in v)
            total = rat.distance(v, d, [1] * N, N)
            inc = total
            tail = F(0)
        else:
            q, den, tail, _ = rat.taylor(G, gd, old, od, F(now) - F(t))
            clip = F(sum(-min(z, 0) for z in q), den)
            inc = rat.distance(v, d, q, den) + rat.sqrt_bounds(tail + clip)[1]
            total += inc
            density += (
                sum(abs(F(a * a, d * d) - F(z, den)) for a, z in zip(v, q)) + tail
            )
        sign = 2 * rat.sqrt_bounds(sum((F(min(a, 0), d) ** 2 for a in v), F(0)))[1]
        # No-event survival p(t)>=p(0)e^(-nt) >= p(0)*2^(-ceil(2nt)).
        lower = rat.sqrt_bounds(F(1, N * (1 << ceil(2 * n * F(now)))))[0]
        denom = min(F(abs(a), d) for a in v) + lower
        certificate = sign + min(total, rat.sqrt_bounds(density)[1], density / denom)
        result.append(
            dict(
                case=path.name,
                t=now,
                root_upper=rat.up_decimal(certificate),
                density_upper=rat.up_decimal(density),
                signed_telescope=rat.up_decimal(total + sign),
                root_gap_upper=rat.up_decimal(sign + density / denom),
                sign=rat.up_decimal(sign),
                local=rat.up_decimal(inc),
                seconds=perf_counter() - start,
            )
        )
        old, od, t = v, d, now
    return result


def main():
    info = []
    proof = []
    witness = []
    for path in sorted(RING.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            r = json.load(f)
        c = r["case"]
        n = c["n"]
        chosen = (
            c["alpha"] == 0.44
            and c["group"] == "train"
            and c["h"] == 0.15
            and c["T"] == 8
            and c["metric"] == "product"
            and c["scheme"] == "rk4"
            and c["initial_cap"] == 0
            and n in (6, 8)
        )
        rigorous = (c["strict"] and n <= 8 and abs(c["T"] - r["reached"]) < 1e-9) or (
            chosen and n == 6
        )
        if not chosen and not rigorous:
            continue
        with np.load(path.with_name(path.name.replace(".json.gz", ".npz"))) as data:
            times = list(data["times"])
            ids = list(data["indices"])
            if rigorous:
                if ids != list(range(len(ids))):
                    raise ValueError("all endpoints required")
                proof.extend(certificates(path, c, times, data))
            if chosen:
                examples = [
                    (j, t)
                    for j, t in zip(ids, times)
                    if t in (0.125, 0.5, 1.0, 2.0, 4.0, 8.0)
                ]
                for (j, t), p in zip(
                    examples, references(n, 0.44, "uniform", [t for j, t in examples])
                ):
                    x = vector(fetch(data, j, n))
                    phys = swssb_observables(p, n)
                    num = swssb_observables(x * x, n)
                    info.append(
                        dict(
                            case=path.name,
                            n=n,
                            arm=c["arm"],
                            cap=c["cap"],
                            t=t,
                            even_weight=num["even_weight"],
                            cmi_0=num["cmi"]["0"],
                            cmi_0_exact=phys["cmi"]["0"],
                            cmi_1=num["cmi"]["1"],
                            cmi_1_exact=phys["cmi"]["1"],
                            negative=np.linalg.norm(np.minimum(x, 0)),
                        )
                    )
                for mode in ("none", "lazy", "active"):
                    start = perf_counter()
                    factor = None
                    fits = 0
                    peak = 0.0
                    hb = 0
                    for j, t in zip(ids, times):
                        x = vector(fetch(data, j, n))
                        if mode == "none":
                            continue
                        if (
                            factor is None
                            or mode == "active"
                            or np.linalg.norm(x - factor * factor) > 0.02
                        ):
                            factor, cs, _ = parity_round(
                                np.sqrt(np.maximum(0.0, x)),
                                n,
                                c["cap"],
                                normalize=False,
                            )
                            hb = max(hb, max(u.shape[-1] for u in cs))
                            fits += 1
                        peak = max(peak, np.linalg.norm(x - factor * factor))
                    witness.append(
                        dict(
                            case=path.name,
                            policy=mode,
                            fits=fits,
                            factor_bond=hb,
                            max_distance=peak if mode != "none" else None,
                            read_and_check_seconds=perf_counter() - start,
                        )
                    )
    table("ring_certificates.csv", proof)
    table("ring_information.csv", info)
    table("ring_witness.csv", witness)


if __name__ == "__main__":
    main()
