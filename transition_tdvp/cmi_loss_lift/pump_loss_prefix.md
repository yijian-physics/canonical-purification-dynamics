# Proposed extension to exact split prefixes of the pump

This is a separate argument for bounded-time sweeps. A [direct matrix test](pump_loss_test.py) checks the gradient factorization and the bond-source inverse identity on 24 sites through forward, reverse and shuffled layers. The [single-bond calculation](pump_loss.md) on a continuous-time input and its numerical checks are independent of this extension.

## Claim and assumptions

Take the same open vacuum pump with zero onsite rate in the staggered gauge, starting from its exact continuous-time state at fixed $`t_0>0`$. Next apply any prefix of physical gain channels grouped into layers. Within a layer each bond appears at most once, in any order. If $`\tau_l`$ bounds every exposure in layer $`l`$, assume

$$
0\le \tau_l\le 1/4,\qquad \sum_l\tau_l\le T.
$$

These sufficient conditions include a bounded interval of forward and reverse sweeps such as those in [gaussian.py](gaussian.py), counting each direction separately. Consider the exact input at the next bond $`S`$ and a further exposure $`0\le h\le 1/4`$ there. Take a contiguous window $`W`$ containing $`S`$, a nonempty exterior $`E`$, and $`m=\mathrm{dist}(S,E)`$ in lattice spacings. For a centered buffer of radius $`b`$ this is $`m=b+1`$. The proposed uniform estimates in nats are

$$
c m^{-2}\le I(S:E\mid W\setminus S)\le C m^{-2},
\qquad
0\le \Delta I\le C h m^{-3}.
$$

At the first or last bond the loss estimate improves to $`C h m^{-5}`$. Constants can depend on $`t_0,T`$ but are independent of size, order, number of layers and window. They can grow with time. This argument does not cover a start at the vacuum $`t_0=0`$, errors in fitting local gates or the separate error from splitting continuous evolution. The powers of $`m`$ in the upper bounds are sharp across this family because the family includes the input before the first layer.

## Covariance structure along the sweep

Let $`D`$ map sites to bonds by $`(Dx)_j=x_j-x_{j+1}`$. Write $`L=D^\top D`$ and $`K=DD^\top`$, the latter a Dirichlet Laplacian on the $`N-1`$ bonds. Use the identity $`\mathbf{1}`$ in the appropriate space. At every prefix we claim

$$
P=D^\top A D,\qquad c\mathbf{1}\preceq A\preceq C\mathbf{1},
\qquad H=\mathbf{1}-P\succeq c\mathbf{1}.
$$

Moreover $`A`$, its inverse $`J`$, $`P`$ and $`H`$ have entries bounded by $`C e^{-c|i-j|}`$. At $`t_0`$ this follows from $`H_0=e^{-t_0 L}`$ and $`A_0=\int_0^{t_0} e^{-uK}\,du`$ using the exponential series.

For an event of duration $`a`$ at bond $`j`$, put $`\rho=(1-e^{-a})/2`$, $`d_j=D^\top e_j`$, $`R_j=\mathbf{1}-\rho\,d_jd_j^\top`$ and $`Q_j=\mathbf{1}-\rho\, e_j e_j^\top K`$. Since $`R_jD^\top=D^\top Q_j`$, the update is

$$
H'=R_j H R_j,\qquad
A'=Q_j A Q_j^\top+\frac{1-e^{-2a}}2 e_j e_j^\top.
$$

To bound products, conjugate each factor by a diagonal weight with entries $`e^{\pm\alpha i}`$, taking $`\alpha=1/4`$. In each layer let $`M`$ be the largest row-sum norm of a partial product including the identity. The following estimate works for products of $`Q`$ or of $`R`$ and their inverses in reverse order,

$$
M\le 1+(e^{\tau_l}-1)(1+e^\alpha)M .
$$

Indeed an inverse replaces $`-\rho`$ by $`(e^a-1)/2`$. For $`Q`$ each row changes at most once with weighted absolute row increment bounded by $`(e^{\tau_l}-1)(1+e^\alpha)M`$. For $`R`$ each row changes at most twice with half this bound per increment. The coefficient of $`M`$ is below one, so $`M\le e^{C\tau_l}`$. Multiplication over layers gives uniform exponential entry bounds on all partial products and inverses, hence uniform operator norms by summing rows and columns.

This proves the lower bounds by congruence from $`A_0,H_0`$. To bound $`A`$ from above, each added rank-one term is propagated by a suffix product. Its contribution in entry $`(i,k)`$ is at most $`C\tau_l e^{-\alpha(|i-j|+|k-j|)}`$. Summing over the distinct bonds in the layer and then over layers gives exponential decay. The propagated initial term satisfies the same type of estimate by convolution. For $`J`$ conjugate $`A`$ by the same weights with sufficiently small exponent. The operator norm of the change is $`O(\alpha)`$ by the exponential row and column bounds. The inverse of the conjugated matrix is then uniformly bounded, proving exponential decay of $`J`$ as well.

## Resolvent bounds

Use $`G,g,D_s`$ from the [positive integral formulas](pump_loss.md#positive-integral-formulas), reserving $`D`$ without subscript for the lattice gradient. They apply to every prefix since the update is unchanged. The loss integrand for either covariance is bounded above by $`Ch(1+s)v^\top D_s v`$, where $`v=d_j/\sqrt 2`$. We will use the variational expression for $`w^\top D_s w`$ in terms of the error of approximating $`Gw`$ by vectors supported in $`W`$.

For holes at any $`s`$ and for particles at $`s\ge1`$, the inverse is uniformly bounded by $`C/(1+s)`$ after exponential conjugation, by the preceding small-perturbation argument. For $`s\ge1`$ the off-diagonal bound gains another factor $`1/s`$ by writing the inverse of $`F+s\mathbf{1}`$ as $`(\mathbf{1}-(F+s\mathbf{1})^{-1}F)/s`$. Truncating $`Gw`$ at the window therefore gives $`D_s\preceq C e^{-cm}(1+s)^{-3}\mathbf{1}`$. Since $`g\succeq (1+s)^{-1}\mathbf{1}`$, the integrated CMI and loss contributions in these ranges are bounded respectively by $`Ce^{-cm}`$ and $`Ch e^{-cm}`$.

For particles write $`s=k^2`$, $`0<k\le1`$. The following estimates use exponential weights $`U_{ii}=e^{\epsilon k r_i}`$, where $`r_i`$ is distance from the active support in site space or bond $`j`$ in bond space. Take $`\epsilon>0`$ sufficiently small. For a real symmetric exponentially decaying matrix $`F`$ with uniform entry constants,

$$
\mathrm{Re}(UFU^{-1})\succeq F-C\epsilon^2 k^2\mathbf{1} .
$$

Here the real part denotes the Hermitian part. Its change in entry $`(i,l)`$ is $`F_{il}[\cosh(\epsilon k(r_i-r_l))-1]`$, giving the bound by row sums. Consequently the conjugated forms of $`P+k^2\mathbf{1}`$ and $`K+k^2 J`$ control respectively

$$
\|Dx\|^2+k^2\|x\|^2,\qquad
\|D^\top y\|^2+k^2\|y\|^2
$$

up to uniform constants. All norms are Euclidean unless specified. Weighted derivative bounds also hold with the weight moved past a nearest-neighbor difference, at cost $`Ck`$ times the weighted norm, since adjacent weights differ by a factor $`1+O(k)`$.

### The pumped direction

For $`x=G d_j`$ an exact identity is

$$
x=D^\top y,\qquad y=(K+k^2 J)^{-1}J e_j,\qquad Dx=J e_j-k^2 J y .
$$

The weighted right hand side $`U J e_j`$ has bounded absolute sum. Testing the conjugated equation against $`Uy`$ and using the Dirichlet inequality $`\|z\|_\infty^2\le 2\|z\|\|D^\top z\|`$ gives

$$
\|D^\top(Uy)\|^2+k^2\|Uy\|^2\le C k^{-1}.
$$

It follows that beyond distance $`m/4`$ the squared norms of $`x`$ and $`Dx`$ are at most $`C k^{-1}e^{-ckm}`$ and $`C(e^{-cm}+k e^{-ckm})`$, respectively. For the second estimate use the displayed formula for $`Dx`$ and boundedness of $`UJU^{-1}`$.

Take $`m\ge 16`$. In the variational expression approximate $`x`$ by a cutoff equal to $`x`$ up to distance $`m/2`$ and tapering linearly to zero by distance $`m`$. Since $`P\preceq C L`$, the energy error is bounded by the tail squared norm of $`Dx`$ plus $`C(k^2+m^{-2})`$ times the tail squared norm of $`x`$. Therefore

$$
v^\top D_s v\le C e^{-cm}+ C e^{-ckm}(k+m^{-2}/k).
$$

Integration against $`2k\,dk`$ gives the $`O(hm^{-3})`$ loss bound. For bounded $`m`$, one can use $`v^\top Gv\le C`$ directly since $`P\succeq c L`$.

### The end bond

By reflection take $`j=0`$. The Dirichlet boundary now improves the estimate to $`\|Uy\|\le C k^{-1/2}`$. To see this, first put $`y_0=(K+k^2\mathbf{1})^{-1}J e_0`$. The Dirichlet Green function is bounded by $`C(l+1)e^{-c k|i-l|}`$ in entry $`(i,l)`$. Indeed with $`2\cosh\theta=2+k^2`$, the positive half-line inverse is

$$
\frac{e^{-\theta|i-l|}-e^{-\theta(i+l+2)}}{2\sinh\theta}
$$

and imposing a second Dirichlet boundary only decreases it by the maximum principle. Since $`J e_0`$ decays exponentially, $`\|U y_0\|\le C k^{-1/2}`$. Now use

$$
y=y_0+k^2(K+k^2J)^{-1}(\mathbf{1}-J)y_0
$$

and the weighted inverse norm bound $`C/k^2`$. This proves the improvement for $`y`$ and bounds the tail squared norm of $`Dx`$ by $`C(e^{-cm}+k^3 e^{-ckm})`$.

For $`x=D^\top y`$ one needs a derivative estimate away from the source. Take a bond cutoff $`\chi`$ vanishing up to distance $`m/8`$ and equal to one beyond $`m/3`$, with slopes bounded by $`C/m`$. Summation by parts gives

$$
\|D^\top(\chi y)\|^2
\le |\langle\chi^2 y,Ky\rangle|
 + C m^{-2}\sum_{i\ge m/8-1}|y_i|^2.
$$

This follows by expanding each squared difference. The correction on a neighboring pair is $`(\chi_i-\chi_{i+1})^2 y_i y_{i+1}`$. Since $`Ky=J e_0-k^2 J y`$, the first term is at most $`C k^{-1/2}e^{-cm}+C k e^{-ckm}`$. Thus the squared norm of $`x`$ beyond $`m/2-1`$ is at most $`C e^{-ckm}(k^2+m^{-2})/k`$, reducing the exponential constant if needed. The same variational cutoff now yields

$$
v^\top D_s v\le C e^{-cm}+ C e^{-ckm}(k^2+m^{-2})^2/k .
$$

Integration against $`2k\,dk`$ gives the edge loss bound $`O(hm^{-5})`$.

### Ordinary CMI

For a lower bound take $`w`$ the site vector in $`S`$ closest to $`E`$. Then $`w^\top g w\le C m`$ by comparison with the Laplacian pinned at the nearest omitted site, or by telescoping along the $`m`$ edges to that site. On the other hand, $`w^\top G w\ge c/k`$ by testing with the vector that equals one at that site of $`S`$ and decays as $`e^{-k r}`$ at distance $`r`$. Its energy is at most $`Ck`$. For $`k\le c'/m`$ with sufficiently small $`c'`$, one generalized eigenvalue of $`(G_{SS},g)`$ is at least two and the other is at least one. Integrating the log determinant gives the lower bound.

For the upper bound let $`w=(e_j+e_{j+1})/\sqrt 2`$. The site-space inequality

$$
\|z\|_\infty^2\le 2\|z\|\|Dz\|+\|z\|^2/N
$$

follows by telescoping squared values from a site below their mean. For $`x=G w`$, applying this inequality to $`Ux`$ and testing its conjugated equation gives

$$
\|D(Ux)\|^2+k^2\|Ux\|^2
\le C k^{-1}(1+(km)^{-1}),
$$

where $`N\ge m`$ was used. The variational cutoff as before then gives

$$
w^\top D_s w\le C e^{-ckm} k^{-1}(1+(km)^{-1})^3 .
$$

The inverse compression on this direction obeys $`w^\top g^{-1}w\le C(k+m^{-1})`$ by extending the fixed values on $`S`$ to $`2^{-1/2}e^{-k r}(1-r/m)_+`$ at distance $`r`$ and evaluating the energy. Also $`v^\top g^{-1}v\le 2`$. In the basis $`w,v`$, the trace of $`g^{-1}D_s`$ is at most twice the sum of products of corresponding diagonal entries by positivity. Combining the two directions bounds the CMI integrand by

$$
2\log\left(1+C e^{-ckm}(1+(km)^{-1})^4\right).
$$

Integrating against $`2k\,dk`$ gives $`O(m^{-2})`$. For bounded $`m`$ one can use $`I\le2\log\dim S`$.

## Scope for lifting

If these estimates are used in the ideal overlap bound from the [one-bond note](pump_loss.md#numerical-check), a bulk event costs at most $`C\sqrt h\,m^{-3/2}`$ in Euclidean distance. Summing this bound over all events by unitarity can grow with system size and with refinement of the time steps. No fixed-width guarantee for a global trajectory follows. The argument assumes exact physical inputs for selecting the ideal gates. The finite-cache Gaussian fit has a separate numerical test.
