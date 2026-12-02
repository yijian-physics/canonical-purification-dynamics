# Running a guarded trajectory

Run from the repository root. These three short examples start at the specified product or odd-sector preparation, evolve to physical time 0.002 and require signed-root error at most 0.01 at every accepted endpoint.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.scalable_siip.run
python3 -m "$m" ring --save-root ring.npz
python3 -m "$m" pump --save-root pump.npz
python3 -m "$m" spin --save-root s120.npz
~~~

Set the physical horizon with `--time` and the error ceiling with `--target`. Pass JSON to `--config` for numerical settings such as `n`, `cap`, `work` and `iterations`. The model configurations have different fields. [Ring options](ring.py) · [Pump options](pump.py) · [S120 options](spin.py)

~~~sh
python3 -m "$m" ring --time 0.01 --target 0.001 --config '{"n":6,"alpha":0.44,"h":0.005}'
python3 -m "$m" pump --time 0.01 --target 0.001 --guard '{"witness_work":24,"method":"schmidt"}'
python3 -m "$m" spin --time 0.01 --target 0.001 --config '{"n":4,"rk":4,"iterations":36}' --guard '{"blocks":[8,32],"seed_first":true}'
~~~

The ring uses outward dyadic bounds by default. Set its certificate order, budget or arithmetic in `--config`. The pump uses the refitted Gaussian witness by default. Its `--guard` parameters are `witness_work`, `retries`, `method` (`schmidt` or `givens`), and `anchor_span`. Select `--pump-sector` for the general particle/hole checker. That checker and the S120 checker use the shared `Control` options in `--guard`. Coherent bounds evaluate exact-arithmetic inequalities in binary64. The optional `--continuous` checks the linear interpolation of stored root tensors in physical operator space and selects the sector checker for the pump. [Coherent controller](control.py) · [Gaussian witness](pump_certificate.py)

The command prints one JSON summary with the maximum accepted bound, attained time, numerical parameters and checker. Exit status 0 means the target held through the horizon. Status 1 means the requested run remained incomplete or its bound failed. Invalid arguments return status 2. If requested, the NPZ contains the last accepted root, including on partial completion, with `t`, `model`, paired-site `site_0`, `site_1`, … tensors for the coherent models. Ring site cores have two diagonal physical values and include virtual parity labels `charge_0` through `charge_N`.
