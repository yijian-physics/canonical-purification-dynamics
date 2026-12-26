from solver import *


def series(
    n,
    cap,
    w,
    initlabel,
    stages,
    radius=0.04,
    shift=0.025,
    relax=0.8,
    iters=8,
    radial=False,
    name="main",
    checkpoint=None,
    resume=None,
):
    tm = time.time()
    print(json.dumps(locals(), default=str), flush=True)
    p0 = stages[0][0] / 100
    from restart import save_progress, read_progress

    signature = json.dumps(
        [n, cap, w, initlabel, stages, radius, shift, relax, iters, radial, Dgs[n]]
    )
    if resume:
        i, err, a, labs = read_progress(resume, signature, n)
        if not 0 < i <= sum(len(s) for _, s in stages):
            raise ValueError("Invalid checkpoint step")
        y = mirror(a) if i % 2 else list(a)
        psi = inputs(n, Dgs[n])
        if i % 2:
            psi = mirror(psi)
        print("resume", i, flush=True)
    else:
        y = init(n, p0, cap, initlabel)
        psi = inputs(n, Dgs[n])
        a, labs = rediscover(y)
        i = 0
        print("start", fmt(check(y, p0)), flush=True)
    offset = 0
    for pc, plan in stages:
        p = pc / 100
        if offset + len(plan) < i:
            offset += len(plan)
            continue
        for op in plan[i - offset :]:
            logs = sweep(a, labs, psi, p, cap, w, int(op), shift, relax, iters, radius, radial)
            z = mirror(a) if i % 2 else list(a)
            err = dist(y, z)
            print(
                pc,
                i + 1,
                fmt(check(z, p)),
                f"{err:.7f}",
                fmt(np.max(logs, axis=0)),
                round(time.time() - tm, 2),
                flush=True,
            )
            psi = mirror(psi)
            a = mirror(a)
            labs = labs[::-1]
            y = z
            i += 1
            if checkpoint:
                save_progress(checkpoint, signature, i, err, a, labs)
        offset += len(plan)
        if len(plan) > 1:
            fn = f"{name}{pc}n{n}b{cap}"
            save(y, fn)
            print("P", fn, fmt(check(ref(y)[0], p)), round(time.time() - tm, 2), flush=True)
    return err
