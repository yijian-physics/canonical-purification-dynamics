"""Full prefix replay from the vacuum. Charge both preparations of a bridge."""

import sys
from time import perf_counter as now, process_time
import numpy as np
from .observe import (
    BUDGET,
    GUARD,
    OBS,
    BRIDGE,
    file,
    save,
    initialize,
    ref,
    model,
    lift,
    bridge,
    digest,
    norm,
    exact_op,
)
from .update import apply, size, metrics, ranked, make_lift
from .isolated import sample
from ...adaptive_local_lift.bridges.prepare import pair_error
from ...adaptive_spatial_siip.crossing_reference import matrix
from ...adaptive_spatial_siip.crossing import exposure, flip
from ...adaptive_spatial_siip.bridge import _target
from factor_tdvp.tangent_solver import matrix_to_mpo


class Replay:
    def __init__(self, arm, n, v):
        self.arm = arm
        self.n = n
        self.v = v
        self.cost = self.cpu = self.obs = 0.0
        self.rows = []
        self.log = []
        self.status = "complete"

    def start(self):
        self.tic = now()
        self.proc = process_time()

    def stop(self):
        self.cpu += process_time() - self.proc
        self.cost += now() - self.tic
        self.timer = now()

    def score(self, t, stage, y, z, **extra):
        self.rows.append(dict(t=t, stage=stage, **pair_error(matrix(y), z), **size(y), **extra))

    def done(self):
        self.obs += now() - self.timer
        if self.cost > BUDGET:
            self.status = "budget"
        if self.obs > OBS:
            self.status = "observer"
        return self.status == "complete"

    def spin(self, times):
        checkpoints = {}
        n, v = self.n, self.v
        self.start()
        if self.arm == "ranked":
            h, l = model.terms(n, v)
            path, s = ranked.evolve(
                None,
                [0.0, *times],
                model.generator(n, h, l),
                strings=(h, l),
                seconds=BUDGET - (now() - self.tic),
            )
            self.stop()
            self.status = s["status"]
            self.log.append(metrics(s))
            for i, (t, y) in enumerate(path):
                self.score(t, "clock", y, ref.root(ref.rho(n, v, t)))
                if t in times:
                    checkpoints[t] = y
            self.done()
        else:
            run = make_lift(n)
            grid = list(lift.grid(times, 0.025))
            self.stop()
            a = x = ref.rho(n, v, 0.0)
            self.done()
            for t, h, anchor in grid:
                self.start()
                ops = lift.strang(n, v, h)
                self.stop()
                self.done()
                for i, op in enumerate(ops):
                    self.start()
                    left, w, gate, cut = run.step(op)
                    self.stop()
                    a = exact_op(a, op)
                    x = ref.root(a) if op.kind == "mix" else exact_op(x, op)
                    q = run.history[-1]
                    self.score(
                        t, "split", run.y.tensors, x, i=i, w=w, defect=q["defect"], op=op.kind
                    )
                    if not self.done():
                        return checkpoints
                self.timer = now()
                z = ref.root(ref.rho(n, v, t))
                self.score(t, "clock", run.y.tensors, z, splitting=norm(x - z))
                self.done()
                if anchor:
                    self.start()
                    checkpoints[t] = run.duplicate()
                    self.stop()
                    self.done()
            self.log.append(run.bill())
        return checkpoints

    def bath(self, t, state):
        n, v = self.n, self.v
        self.timer = now()
        a = ref.rho(n, v, t)
        self.done()
        if self.arm == "ranked":
            self.start()
            z = [u.copy() for u in state]
            end, det = exposure(t, 20.0)
            if t == model.TC:
                assert -0.5 * np.expm1(-2 * end) == 0.5
            for j in range(0, n - 1, 2):
                op = {j: model.X, j + 2: model.X}
                path, s = ranked.expose(
                    z, op, end, seconds=max(0.0, BUDGET - self.cost - (now() - self.tic))
                )
                z = path[-1][1]
                if det and s["status"] == "complete":
                    z = flip(z, op)
                self.stop()
                self.status = s["status"]
                self.log.append(dict(j=j, t=t, **metrics(s)))
                for u, y in path[1:]:
                    b = exact_op(a, lift.Op("mix", j, 3, -0.5 * np.expm1(-2 * u)))
                    self.score(t, "bath", y, ref.root(b), j=j, u=u)
                if self.status != "complete":
                    return None
                a = exact_op(a, lift.Op("mix", j, 3, -np.expm1(-t)))
                if det:
                    self.score(t, "det", z, ref.root(a), j=j)
                if not self.done():
                    return None
                self.start()
            self.stop()
        else:
            self.start()
            layer = state.duplicate()
            ops = lift.reconstruct(n, t)
            for i, op in enumerate(ops):
                layer.step(op)
                self.stop()
                a = exact_op(a, op)
                self.score(
                    t,
                    "bath",
                    layer.y.tensors,
                    ref.root(a),
                    j=op.j,
                    op=op.kind,
                    defect=layer.history[-1]["defect"],
                )
                if not self.done():
                    return None
                self.start()
            z = [u.copy() for u in layer.y.tensors]
            self.stop()
            self.log.append(layer.bill())
        assert norm(a - ref.rho(n, v, t, True)) < 1e-11
        self.score(t, "joined_input", z, ref.root(ref.rho(n, v, t, True)))
        self.done()
        return z

    def report(self):
        return dict(
            cost=self.cost,
            cpu=self.cpu,
            observer=self.obs,
            rows=self.rows,
            log=self.log,
            status=self.status,
        )


def connected(n, v, arm, join):
    start = now()
    times = [0.001, 0.01, *BRIDGE] if join else [0.001, 0.01, 0.2, 0.5, 0.85]
    copies = 2 if join else 1
    reports = []
    charges = []
    states = {}
    for _ in range(copies):
        run = Replay(arm, n, v)
        values = run.spin(times)
        costs = [(run.cost, run.cpu)]
        for t in BRIDGE if join else [0.85]:
            if run.status != "complete":
                break
            c, cpu = run.cost, run.cpu
            val = run.bath(t, values[t]) if join else values[t]
            costs.append((run.cost - c, run.cpu - cpu))
            if val is not None:
                if isinstance(val, list):
                    states.setdefault(t, []).append(val)
                else:
                    states.setdefault(t, []).append(val.y.tensors)
        reports.append(run.report())
        charges.append(costs)
    out = []
    for i, t in enumerate(BRIDGE if join else [0.85]):
        if len(states.get(t, [])) != copies:
            continue
        before = now()
        y = [x for group in states[t] for x in group]
        if join:
            assert digest(states[t][0]) == digest(states[t][1])
        # Full spin schedules charged even for an intermediate snapshot.
        price = sum(a[0][0] + a[i + 1][0] for a in charges)
        cpu = sum(a[0][1] + a[i + 1][1] for a in charges)
        if price > BUDGET:
            continue
        j = n - 1 if join else n // 2 - 1
        seq = [
            r
            for r in reports[0]["rows"]
            if (r["stage"] in ("split", "clock") and r["t"] <= t) or r["t"] == t
        ]
        key = "pair_error" if join else "error"
        margin = copies * GUARD
        errors = [max(r[key] + margin, r["error"] + GUARD) for r in seq]
        first = next((k for k, e in enumerate(errors) if e >= 0.01), None)
        data = dict(
            t=t,
            first_miss=seq[first]["stage"] if first is not None else None,
            first_time=seq[first]["t"] if first is not None else None,
            prep_peak=max(errors),
            prep=price,
            input=digest(y),
        )
        path, row, g = apply(y, j, 2, bridge.S, arm, BUDGET - price)
        if join:
            exact = ref.root(ref.rho(n, v, t, True))
            bridge.gatecheck(exact)
            half = matrix_to_mpo(exact, n)
            radius = norm(matrix(half.tensors) - exact)
            result = sample(
                path,
                row,
                lambda u: _target(half.tensors, u),
                bridge.S,
                BUDGET - price,
                margin + 2 * radius,
            )
        else:
            a = ref.rho(n, v, t)

            def target(u):
                z = ref.root(exact_op(a, lift.Op("mix", j, 2, -0.5 * np.expm1(-2 * u))))
                return matrix_to_mpo(z, n).tensors

            result = sample(path, row, target, bridge.S, BUDGET - price)
        if first is None and not result["pass"]:
            data.update(first_miss="probe", first_time=t)
        data.update(
            peak=max(result["peak"], max(errors)),
            cost=price + row["seconds"],
            cpu=cpu + row["cpu"],
            observer=now() - before - row["seconds"],
            passed=first is None and result["pass"],
            update=result,
        )
        out.append(data)
    return dict(
        n=n,
        total=n * copies,
        v=v,
        arm=arm,
        bridge=join,
        reports=reports,
        checks=out,
        wall=now() - start,
    )


def jobs():
    for n in [5, 7]:
        for arm in ("ranked", "lift"):
            yield f"own-bridge-{n}-{arm}", (n, 0.5, arm, True)
    for arm in ("ranked", "lift"):
        yield f"own-center-7-{arm}", (7, 1.4, arm, False)


if __name__ == "__main__":
    initialize()
    for label, args in jobs():
        if file(label).exists() or (sys.argv[1:] and label not in sys.argv[1:]):
            continue
        print(label, flush=True)
        save(label, connected(*args))
