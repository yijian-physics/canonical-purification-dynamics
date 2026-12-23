"""Stage breakdowns of the nine-spin A/B integration and Newton residuals."""

from statistics import median

from .cross import ROOT, folder
from ..adaptive_spatial_siip.crossing_audit import read, write


def stages(path, arm):
    rows = read(path, "calls.csv.gz")
    accepted = read(path, "steps.csv.gz")
    for phase in ("A", "B"):
        group = [r for r in rows if r["phase_id"] == phase]
        output = [r for r in accepted if r["phase"] == phase]

        def values(key):
            return [x.get(key, 0.0) or 0.0 for x in group]

        times = {
            k: sum(values(k))
            for k in (
                "forces",
                "corrected",
                "iterations",
                "misses",
                "retries",
                "setup_s",
                "solve_s",
                "retract_s",
                "source_s",
                "measured_s",
                "observer_s",
            )
        }
        high = {
            k: max(values(k))
            for k in ("max_res", "max_dim", "work_rank", "max_rank", "compression", "newton_update")
        }
        extra = {}
        if arm == "baseline" and (path / "forces.csv.gz").exists():
            counts = [v for v in read(path, "forces.csv.gz") if (v["k"] < 0) == (phase == "A")]
            extra.update(matvecs=sum(v["matvecs"] for v in counts))
        if arm == "candidate":
            extra = dict(
                matvecs=sum(values("matvecs")),
                adaptive_misses=sum(values("adaptive_misses")),
                inexact_steps=sum(values("inexact_steps")),
                action_s=sum(values("action_s")),
                scratch_bytes=max(values("scratch_bytes")),
                fallbacks=sum(values("fallbacks")),
                active_dim=max(values("active_dim")),
            )
        yield dict(
            arm=arm,
            phase=phase,
            calls=len(group),
            peak=max(x["error"] for x in output),
            final=output[-1]["error"],
            **times,
            **high,
            **extra,
        )


def residuals(path):
    details = read(path, "forces.csv.gz")
    for stage in ["A", "B", "B1", "B2", "B3+"]:

        def include(r):
            if r["k"] < 0:
                return stage == "A"
            if stage == "B":
                return True
            return stage == ("B1" if r["force"] == 0 else "B2" if r["force"] == 1 else "B3+")

        rows = [r for r in details if include(r)]
        assert rows

        def values(key):
            return [r[key] for r in rows]

        norms = values("source_norm")
        rel = values("rel")
        absolute = [a * b for a, b in zip(norms, rel)]
        yield dict(
            stage=stage,
            count=len(rows),
            iterations=sum(values("iterations")),
            max_iter=sum(x == 48 for x in values("iterations")),
            misses=sum(x > 2e-5 for x in rel),
            misses_at_limit=sum(r["iterations"] == 48 and r["rel"] > 2e-5 for r in rows),
            adaptive_misses=sum(r["rel"] > r["rtol"] for r in rows),
            negative_curvature=sum(x == "True" for x in values("negative")),
            median_rhs=median(norms),
            median_rel=median(rel),
            worst_rel=max(rel),
            median_abs=median(absolute),
            worst_abs=max(absolute),
        )


def main(extended=False):
    key = "primary_9_0.5"
    rows = []
    for arm, sub in (("baseline", "cross_base"), ("candidate", "cross_candidate")):
        root = ROOT / sub
        if extended:
            root = root / "extended"
        path = folder(root, key)
        rows.extend(stages(path, arm))
        if (path / "forces.csv.gz").exists():
            write(root / "newton.csv", list(residuals(path)))
    write(ROOT / "cross_stages.csv", rows)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--extended", action="store_true", default=(ROOT / "cross_base" / "extended").is_dir()
    )
    main(p.parse_args().extended)
