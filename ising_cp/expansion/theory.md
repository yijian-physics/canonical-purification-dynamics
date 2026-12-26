# Z dephasing near the completely dephased endpoint

## Local expansion with a size-dependent error

Write $t=1-2p$, $a_x=\langle x|\psi_0\rangle>0$ for even-parity Z strings, and $Y=\sqrt\rho$. All terms below are restricted to even parity. For this finite open Ising chain, $\rho_{xy}=a_xa_y t^{|x\oplus y|}$, and the positive root is analytic in $t^2$ near $t=0$ at each finite $N$. For $u=\{i,j\}$, let $C_s=\langle X_s\rangle_0=\sum_x a_x a_{x\oplus s}$ and $\mu_u(x)=a_xa_{x\oplus u}/C_u$.

The rows $f_x(v)=Y_{x,x\oplus v}/a_x$ are unit vectors because $(Y^2)_{xx}=a_x^2$. Hence there is an exact identity at **all** noise strengths,

$$
1-G_X/C_u=\tfrac12\mathbb E_{\mu_u}\sum_{v\text{ even}}(f_x(v)-f_{x\oplus u}(v))^2.
$$

At $t=0$, $f_x(v)=\delta_{v,0}$. The coefficient of $t^2$ is supported on $|v|=2$ and equals $h_v(x)=a_{x\oplus v}/(a_x+a_{x\oplus v})$. This follows by solving $DA+AD=\rho^{(2)}$ for the first correction $A$ to $D=\mathrm{diag}(a)$. Thus

$$
1-G_X/C_u=t^4K_4+O_N(t^6),\qquad
K_4=\tfrac12\mathbb E_{\mu_u}\sum_{|v|=2}(h_v(x)-h_v(x\oplus u))^2.
$$

An explicit upper bound is $K_4\le \sum_{|v|=2} C_{u\oplus v}/(8 C_u)$. To prove it, symmetrize $x\leftrightarrow x\oplus v$, writing $a,b,c,d$ for the four amplitudes at $x,x\oplus u,x\oplus v,x\oplus u\oplus v$. Set $q=(ad+bc)/[(a+c)(b+d)]$. The absolute difference of the two $h$ terms is at most $q$, so $(ab+cd)(h-h')^2\le (ad+bc)q(1-q)\le (ad+bc)/4$. Sum over $x$ and $v$. If the equal-time Ising four-point function is bounded above by the sum over products of two-point functions, $C_{ij}\lesssim |i-j|^{-1/4}$, and $C_u\asymp N^{-1/4}$, the bound is $O(N^{7/4})$. It does not force equality of the power.

To get the sixth order term, only the $|v|=2$ entries of the coefficient $B$ of $t^4$ in $Y$ are needed. The relation $DB+BD=\rho^{(4)}-A^2$ gives

$$
b_v(x)=B_{x,x\oplus v}/a_x=-h_v(x)\sum_{|w|=2, |w\cap v|=1} h_w(x) h_{v\oplus w}(x\oplus v).
$$

With $\Delta_u g(x)=g(x)-g(x\oplus u)$, the coefficient of $t^6$ in $1-G_X/C_u$ is $K_6=\mathbb E_{\mu_u}\sum_{|v|=2}\Delta_u h_v\Delta_u b_v$. In particular $t^2 |K_6|/K_4$ tests the breakdown of a truncation at fourth order. Neither series nor numerical evidence supplies a uniform error bound in $N$.

## Sampling and checks

- Use the orthogonal polar factor $G$ of the bidiagonal matrix with unit diagonal and $-1$ on the first lower diagonal. For $Z=\mathrm{diag}((-1)^{x_i})$, the Born probability is $a_x^2=2^{-N}\det(I+ZG)$ by Wick expansion. Draw independent strings by successive conditional determinant pivots. At each step sample $z_i=+1$ with probability $(1+G^{\rm cond}_{ii})/2$ and update the remaining matrix by a Schur complement with pivot $z_i+G^{\rm cond}_{ii}$.
- The ratio $a_{x\oplus v}/a_x$ equals the absolute Pfaffian of the principal minor indexed by $v$ of the skew matrix $2(I+ZG)^{-1}-I$. This follows by changing the signs in rows $v$ of $ZG$ and using the determinant lemma. Only minors of size zero, two or four are needed.
- For any observable invariant under $x\leftrightarrow x\oplus u$, average over Born samples with bounded weight $2R/(1+R^2)$ for $R=a_{x\oplus u}/a_x$. Pairing strings shows that the mean weight is $C_u$ and the normalized weighted average gives the requested expectation under $\mu_u$. Reported standard errors use the delta method for the ratio of averages. They exclude finite-size and power-fit systematics. Different distances at a common size in zfinal.csv share draws. Kends restricts the sum to pairs intersecting the probe.
- The sixth-order calculation uses at most 600 randomly sampled pairs $v$ with replacement per string. It sums over the internal site of $w$ exactly. The fourth-order calculation sums over all pairs. All geometries use a central pair with zero-based $i=\lfloor(N-r)/2\rfloor$, $j=i+r$.
- The exact check compares three evaluations on small systems, by direct summation over ground-state amplitudes, by dense roots and extrapolation in $t^2$, and by Gaussian sampling.

## Reproduction

Use Python with NumPy 2+, SciPy and a C++17 compiler on Linux.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++17 -fPIC -O3 -march=native -fno-math-errno -shared zcoeff.cpp -o libzcoeff.so
g++ -std=c++17 -fPIC -O3 -march=native -fno-math-errno -shared zsix.cpp -o libzsix.so
python zcoeff.py zfinal.csv 8,100000 16,100000 32,50000 64,20000 128,10000 256,12000 512,3000
python zcheck.py
python zcheck6.py
python zsix.py zsix.csv 8,100000 16,50000 32,25000 64,10000 128,5000 256,2000
python scaling.py
```
