# A pump bond loses much less information than the state carries

Consider the open vacuum pump at zero onsite rate, $`\gamma=0`$. Apply **one** additional physical bond channel of exposure $`h>0`$ to the exact continuous-time state at $`t>0`$. The full-exterior conditional mutual information $`I=I(S:E\mid B)`$ and its loss $`\Delta I=I_{\rm in}-I_{\rm out}`$ have different power laws.

| Bond $`S`$ | Window width | $`I`$ | $`\Delta I`$ | $`\Delta I/I`$ |
|:--|:--|:--|:--|:--|
| First | $`b+2`$ | $`\Theta(b^{-2})`$ | $`\Theta(b^{-5})`$ | $`\Theta(b^{-3})`$ |
| Center, even $`N`$ | $`2b+2`$ | $`\Theta(b^{-2})`$ | $`\Theta(b^{-3})`$ | $`\Theta(b^{-1})`$ |

Here $`b`$ sites on each available side form the buffer $`B`$, $`W=S\cup B`$ and $`E`$ contains **all** remaining sites. The estimates hold as $`b`$ grows, uniformly in $`N`$ while at least one site remains outside on each available side, i.e. $`N\ge b+3`$ at the edge and $`N\ge 2b+4`$ for the even chain at the center. Constants can depend on fixed $`t`$ and $`h`$. We use natural logs and fermionic mode restrictions throughout. In the bulk, the disjoint mode entropies need not agree with spin entropies computed by tracing out intervening sites in a fixed Jordan–Wigner order.

The slow modes of the pump have nearly constant wave functions in a staggered gauge. The channel acts on a **difference** of neighboring sites. In the bulk that difference suppresses long wavelengths by one power of momentum. At the open end the reflecting boundary provides another power. The channel can substantially change the density while losing very little information about the exterior.

## Numerical check

These [data](results/pump_loss.csv) use $`N=2048`$, $`t=1`$. The occupation gain is the total number of particles added on the bond in expectation. The last column is the ideal one-step lift estimate $`d_* \le \sqrt{2-2e^{-\Delta I/2}}`$ evaluated on the exact input.

| Bond | $`h`$ | $`b`$ | Occupation gain | $`I`$ | $`\Delta I`$ | Upper estimate |
|:--|--:|--:|--:|--:|--:|--:|
| First | 1 | 8 | 0.10552 | 0.010131 | 7.8044e-6 | 0.002794 |
| Center | 1 | 8 | 0.08062 | 0.011039 | 2.3769e-4 | 0.01542 |
| First | 0.125 | 8 | 0.02699 | 0.010131 | 2.1992e-6 | 0.001483 |
| Center | 0.125 | 8 | 0.02062 | 0.011039 | 6.7420e-5 | 0.008211 |
| First | 0.125 | 256 | 0.02699 | 1.6015e-5 | 2.6634e-13 | 5.161e-7 |
| Center | 0.125 | 256 | 0.02062 | 1.6823e-5 | 3.7457e-9 | 6.120e-5 |

At $`h=0.125`$ the scaled quantities approach order-one values.

| $`b`$ | First $`b^2 I`$ | First $`b^5\Delta I`$ | Center $`b^2 I`$ | Center $`b^3\Delta I`$ |
|--:|--:|--:|--:|--:|
| 64 | 0.9814 | 0.2485 | 0.9981 | 0.05821 |
| 128 | 1.0191 | 0.2770 | 1.0386 | 0.06085 |
| 256 | 1.0496 | 0.2928 | 1.1025 | 0.06284 |

The estimate uses [Theorem 2′ of *Lifting the mixed to the pure*](https://arxiv.org/html/2610.41926v1), applied to the exterior and the whole window. In Jordan–Wigner order group $`W`$ first, with the active bond first within $`W`$. The density matrix is even. The gain channel has an even no-jump Kraus operator and an odd jump operator, so choosing environment states of matching parity gives a fixed-parity dilation. The channel acts on the first factor and preserves $`BE`$. Thus its loss of mutual information across $`W:E`$ equals $`\Delta I`$ by the chain rule. On the doubled window one can take an even unitary completion. In particular, both canonical vectors have the same fixed total parity, so their cross operator after tracing the doubled exterior is block diagonal in doubled-window parity. Performing the overlap-maximizing polar completion in each block gives the unrestricted optimum. After aligning the phase, the theorem's overlap lower bound $`e^{-\Delta I/2}`$ yields the stated Euclidean distance bound.

The ideal one-step distance bound scales as $`O(b^{-5/2})`$ at the edge and $`O(b^{-3/2})`$ in the center. The incoming CMI by itself gives only $`O(b^{-1})`$. The improvement is algebraic. These estimates do not prove exponential screening, optimality of a specific Gaussian gate, or uniform accuracy of repeated gates on changed inputs. [The trajectory code](gaussian.py) checks actual gates separately.

## Positive integral formulas

Let $`L`$ be the path Laplacian in site order $`0,\ldots,N-1`$, with off-diagonal entries $`-1`$ on bonds and diagonal equal to the degree. Staggering the sign on every other site turns the original pump into a difference pump. Write $`H=e^{-tL}`$ for holes and $`P=\mathbf{1}-H`$ for particles. Set

$$
v=(e_j-e_{j+1})/\sqrt 2,\qquad p=1-e^{-2h},\qquad R=\mathbf{1}+(e^{-h}-1)vv^\top.
$$

The physical bond update is $`H'=RHR`$, $`P'=RPR+pvv^\top`$. It adds $`p\,v^\top H v\ge p e^{-4t}>0`$ particles, uniformly in $`N`$.

For $`A=P,H`$ and $`s>0`$ define

$$
G=(A+s\mathbf{1})^{-1},\qquad
g=[(A_W+s\mathbf{1})^{-1}]_{SS},\qquad D_s=G_{SS}-g\succeq0 .
$$

Subscripts denote principal submatrices and $`v`$ is restricted to its two sites when appropriate. The entropy of a mode set is a sum over eigenvalues of its restricted covariance. For each eigenvalue $`x`$,

$$
-x\log x-(1-x)\log(1-x)
=\int_0^\infty \log\frac{(s+x)(s+1-x)}{s(s+1)}\,ds .
$$

Using complementary minors for the two entropy differences $`S(W)-S(B)`$ and $`S(SBE)-S(BE)`$ gives

$$
I=\sum_{A=P,H}\int_0^\infty
\log\det(\mathbf{1}+g^{-1/2}D_s g^{-1/2})\,ds .
$$

The channel preserves $`B`$ and $`BE`$. On the full chain the determinant ratio $`\det(A'+s\mathbf{1})/\det(A+s\mathbf{1})`$ is $`1-p+p c_A v^\top G v`$, where $`c_H=s`$ and $`c_P=1+s`$. The same calculation on $`W`$ uses $`g`$ in place of $`G`$. Therefore

$$
\Delta I=\sum_{A=P,H}\int_0^\infty
\log\left(1+\frac{p c_A v^\top D_s v}{1-p+p c_A v^\top g v}\right)\,ds .
$$

The last expression isolates the response along the pumped mode. In particular, it avoids subtracting two nearby CMIs.

## Why the powers differ

### Reduction to a path resolvent

For a vector $`w`$ on $`S`$, the restricted inverse solves a quadratic minimization problem. With $`\|x\|_K^2=x^\top Kx`$,

$$
w^\top D_s w=\min_{\mathrm{supp}y\subset W}
\|Gw-y\|_{A+s\mathbf{1}}^2 .
$$

For $`A=H`$ at all shifts and $`A=P`$ at $`s\ge1`$, $`G`$ has an exponentially small tail. Indeed, the scalar inverse as a function of $`L`$ is analytic on a fixed complex neighborhood of $`[0,4]`$ for these parameters. After subtracting the constant $`1/s`$ for $`s\ge1`$, its magnitude is at most $`C_t(1+s)^{-2}`$ there. Truncating the Chebyshev expansion at degree $`b`$ gives operator error $`C_t e^{-c_t b}(1+s)^{-2}`$, and a degree-$`b`$ polynomial in the tridiagonal $`L`$ sends $`w`$ into $`W`$. Thus $`D_s\preceq C_t e^{-c_t b}(1+s)^{-3}\mathbf{1}`$. Since $`g\succeq (1+s)^{-1}\mathbf{1}`$ and $`1-p>0`$, integrating these ranges contributes exponentially little to either quantity.

For particles at $`0<s\le1`$ put $`z=\log(1+s)/t=2\cosh\kappa-2`$. Then $`ds\asymp_t\kappa\,d\kappa`$ on a bounded interval $`0<\kappa\le K_t`$. We have $`P+s\mathbf{1}\asymp_t L+z\mathbf{1}`$ in positive matrix order and

$$
G=\frac{(L+z\mathbf{1})^{-1}}{t(1+s)}+R_z(L),\qquad
R_z(x)=e^{-tz}\left(\frac{1}{1-e^{-t(x+z)}}-\frac{1}{t(x+z)}\right).
$$

The singularity of $`R_z`$ at $`x=-z`$ is removable, so the remainder has a uniform exponentially accurate degree-$`b`$ approximation as above. Let $`g_L,D_L`$ denote the compressed inverse and exterior correction defined using $`L+z\mathbf{1}`$ in place of $`A+s\mathbf{1}`$. Inversion of the window comparison gives $`g\asymp_t g_L`$. Applying the triangle inequality in both directions to the minimum-distance formula and squaring gives

$$
c D_L-Ce^{-cb}\mathbf{1}\preceq D_s\preceq C D_L+Ce^{-cb}\mathbf{1} .
$$

Also $`v^\top G v\le C v^\top(L+z\mathbf{1})^{-1}v\le C/2`$, since $`|v^\top x|^2\le x^\top Lx/2`$. Thus the denominator in the loss formula is bounded above and away from zero and its log argument is bounded. Up to constant factors and exponentially small additive errors, the loss equals the integral of $`\kappa v^\top D_L v`$.

### Green functions for the edge and center

At the edge put $`\ell=N`$, $`M=b+2`$. At the center reflect about the pumped bond, splitting into even and odd sectors of length $`\ell=N/2`$, with $`M=b+1`$ retained sites per sector. Index from the center outward after folding. The even sector is a Neumann path and the odd sector has first diagonal entry 3 instead of 1. The pumped mode is the odd endpoint vector up to sign. Put $`a=M+1/2`$.

On a Neumann path the exterior correction on the support is rank one,

$$
w^\top D_L w =
\frac{\cosh((\ell-a)\kappa)}
{\sinh\kappa\,\sinh(\ell\kappa)\cosh(a\kappa)}
\left[\sum_i w_i\cosh((i+1/2)\kappa)\right]^2 .
$$

Indeed the difference of the full and restricted solutions is homogeneous on the first $`M`$ sites, with boundary value at the first omitted site $`M`$ given by the full solution there. The left homogeneous solution is $`\cosh((i+1/2)\kappa)`$ and the right one is $`\cosh((\ell-i-1/2)\kappa)`$. Matching their discrete derivatives at the source gives the Green denominator $`\sinh\kappa\,\sinh(\ell\kappa)`$. At the edge the squared bracket for $`v`$ is $`2\sinh^2\kappa\,\sinh^2(\kappa/2)\asymp_t\kappa^4`$.

In the odd sector the left homogeneous solution changes to $`\sinh((i+1/2)\kappa)`$, giving the central bond response

$$
v^\top D_L v=
\frac{\sinh^2(\kappa/2)\cosh((\ell-a)\kappa)}
{\sinh\kappa\,\cosh(\ell\kappa)\sinh(a\kappa)} .
$$

Since $`\ell\ge M+1`$, the two responses are bounded above by $`C\kappa^\nu e^{-2a\kappa}/(1-e^{-2a\kappa})`$, with $`\nu=3`$ at the edge and $`\nu=1`$ at the center. Matching lower bounds hold for $`1/2\le a\kappa\le1`$. Integrating with measure $`\kappa\,d\kappa`$ proves the two loss powers $`b^{-(\nu+2)}`$.

### The ordinary CMI retains a common slow mode

For the Neumann response the rank-one coefficient is at most $`C e^{-2a\kappa}/[\kappa(1-e^{-2a\kappa})]`$. Its vector $`u_i=\cosh((i+1/2)\kappa)`$ on the support satisfies

$$
u^\top g_L^{-1}u \le C(\kappa+M^{-1}).
$$

To see this, minimize the energy of the window matrix $`L_W+z\mathbf{1}`$ with the support values fixed to $`u`$. From the last fixed site $`j`$ (1 at the edge and 0 in the even sector), extend by $`x_i=u_j e^{-\kappa(i-j)}(M-i)/(M-j)`$ through the Dirichlet point $`M`$. Summing the squared gradients and the mass term gives the claimed upper bound.

Combining these estimates with the odd response and $`g_L^{-1}=O_t(1)`$ bounds the largest eigenvalue of $`g^{-1/2}D_s g^{-1/2}`$ by

$$
C e^{-2a\kappa}\big[1+(a\kappa)^{-2}\big]+Ce^{-cb}.
$$

Integrating twice the log of one plus this expression against $`\kappa\,d\kappa`$ gives $`O(b^{-2})`$. The logarithmic singularity is integrable. For the converse take the first site vector $`w=e_0`$ in the Neumann sector. Where $`1/2\le a\kappa\le1`$, the explicit formula gives $`w^\top D_L w\ge c M`$ while $`w^\top g_L w\le M`$ by comparison with the zero-mass path pinned at site $`M`$. Thus at least one generalized eigenvalue of $`(D_s,g)`$ stays bounded below there. The resulting integral is $`\Omega(b^{-2})`$, completing the estimates.

## Exact leading coefficients

The size dependence is explicit. Suppose $`N/|W|=\ell/M\to\eta\in[1,\infty]`$ while the exterior remains nonempty on each available side. Define

$$
\lambda(k)=4\sin^2(k/2),\quad
q=1-p+\frac{p}{\pi}\int_0^\pi\frac{f(k)}{1-e^{-t\lambda(k)}}\,dk ,
$$

where $`f(k)=\lambda(k)\sin^2 k`$ on the first bond and $`f(k)=\lambda(k)/2`$ on the center bond. With $`\zeta`$ denoting the Riemann zeta function,

$$
\begin{aligned}
\lim b^2 I &= \frac{7t\zeta(3)}8(1+\eta^{-2}),\\
\lim b^5\Delta I_{\rm edge} &= \frac{3p\zeta(5)}{2q}\left(\frac{15}{16}+\eta^{-5}\right),\\
\lim b^3\Delta I_{\rm center} &= \frac{p\zeta(3)}{4q}\left(1+\frac34\eta^{-3}\right).
\end{aligned}
$$

At $`t=1`$, $`h=0.125`$ and $`\eta=\infty`$ the three coefficients are $`1.05180`$, $`0.30989`$ and $`0.063486`$. The table above still has a finite aspect ratio. In [the coefficient tests](pump_loss_test.py), we use $`M`$ in place of $`b`$ (their ratio tends to one) and the measured $`N/|W|`$ in the prediction. At $`b=256`$ both scaled quantities agree within 2% for both bond positions, both at $`N=2048`$ and with just one omitted site on each available side.

### Derivation

Fix $`u=M\kappa>0`$. Work in one path sector at a time. Set $`K=L+z\mathbf{1}`$ and $`F=P+s\mathbf{1}=(1+s)(\mathbf{1}-e^{-tK})`$. Let $`d=K^{-1}w-y_*`$, where $`y_*`$ minimizes the $`K`$-energy error on the retained interval. Then $`Kd=\beta e_M`$ for a scalar $`\beta`$. Indeed it vanishes in the retained interval by the normal equations, and the tridiagonal matrix couples to only the first omitted site. Put $`r=(K^{-1})_{MM}`$. Both path Green functions give $`r\asymp_u M`$. Hence

$$
\frac{\beta^2 r^2}{(F^{-1})_{MM}}
\le \min_{\mathrm{supp}y\subset W}\|d-y\|_F^2
\le d^\top Fd \le t(1+s)\beta^2 r .
$$

The lower bound keeps just the constraint at site $`M`$. Since $`(F^{-1})_{MM}=r/[t(1+s)]+O_t(1)`$, the ratio of the two bounding coefficients tends to one. Returning to $`Gw`$ via the analytic remainder estimate gives

$$
w^\top D_s w=\frac{1+O_{t,u}(M^{-1})}{t(1+s)}\,w^\top D_L w
 +O_{t,u}(e^{-cb})\|w\|^2.
$$

For the CMI, write its integrand as $`-\log\det(\mathbf{1}-G_{SS}^{-1/2}D_sG_{SS}^{-1/2})`$. In the Neumann sector put $`U_i=\cosh((i+1/2)\kappa)`$ on the support. The unrestricted path Green function gives

$$
G_{SS}=\frac{\coth(\ell\kappa)}{t(1+s)\sinh\kappa}UU^\top+O_{t,u}(1).
$$

This matrix is bounded below by $`(1+s)^{-1}\mathbf{1}`$. Taking the Schur complement along $`U`$ thus gives $`U^\top G_{SS}^{-1} U`$ asymptotic to the reciprocal of the displayed coefficient. The coefficient of $`UU^\top`$ in $`D_L`$ is $`(\coth(\ell\kappa)-\tanh(a\kappa))/\sinh\kappa`$. The only surviving normalized eigenvalue is consequently $`1-\tanh u\,\tanh(\eta u)`$. The odd response vanishes. Since $`M^2 ds\sim2tu\,du`$, the common CMI coefficient is

$$
2t\int_0^\infty u\log(\coth u\,\coth(\eta u))\,du .
$$

For the loss, $`v^\top D_s v\to0`$, and $`1-p+p(1+s)v^\top g v\to q`$ by the cosine mode sum for $`G`$. The mode weights vanish at $`k=0`$, so the integrand defining $`q`$ is bounded there. At the center only odd cosine indices contribute, giving the factor $`1/2`$ in $`f`$. Substitution of the two path responses gives the respective loss coefficients

$$
\frac{p}{q}\int_0^\infty u^4\left[\coth(\eta u)-\tanh u\right]du,\qquad
\frac{p}{2q}\int_0^\infty u^2\left[\coth u-\tanh(\eta u)\right]du.
$$

The preceding exponential and small-$`\kappa`$ bounds justify integration of these limits. The additive exponentially small terms vanish after multiplication by any of the stated powers of $`M`$. Expanding the hyperbolic functions and log in exponentials gives the three zeta values above.

## Reproduction and numerical precision

Run from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.cmi_loss_lift.pump_loss
python3 -m pytest -q transition_tdvp/cmi_loss_lift/pump_loss_test.py
~~~

[The script](pump_loss.py) evaluates $`D_s`$ without subtracting two inverse blocks. Let $`Z`$ embed the two support modes in $`W`$ and $`Y=A_{EW}(A_W+s\mathbf{1})^{-1}Z`$. The quadratic minimum gives $`D_s=Y^\top G_{EE}Y`$ in that basis. The full inverse uses all $`N`$ cosine modes, including the zero mode. Only heat-kernel couplings far across the window edge are dropped, using a reflected Bessel kernel with tail bounded by $`2\exp[-R+2t(\cosh 1-1)]`$ at $`R=\lceil100+2t\rceil`$. The zero-mode projection for small particle shifts is computed by summing the window equation.

We integrate on $`\log s\in[-80,48)`$ with spacing 0.2. Repeating at spacing 0.4 changes the loss by at most $`5.3\times10^{-13}`$ relative and CMI by at most $`1.5\times10^{-13}`$ relative over 944 rows. These shifts check discretization only. [Independent tests](pump_loss_test.py) compare against four-entropy subtraction at $`N=18`$ and check both path Green functions directly.
