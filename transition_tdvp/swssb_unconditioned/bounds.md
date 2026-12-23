# What the local channel loses

Let $S$ be the three clock sites, $B$ the two buffers and $E$ every remaining site. The classical channel $K(y\mid s)$ acts on $S$ and leaves $B,E$ fixed. Let $P$ and $Q$ denote the exact input and output laws, with canonical roots $X=\sqrt P$ and $Y=\sqrt Q$. Both [unitary prescriptions](lift.py) act on the triple at fixed buffer word $b$. For a diagonal density matrix the signed root lives on basis vectors $|s\rangle|s\rangle$. Extend any real orthogonal map on this subspace by the identity on its complement to obtain a doubled-site unitary.

Define the ordinary conditional mutual information and its change in nats,

$$
I=I_P(S:E\mid B),\qquad
L=I_P(S:E\mid B)-I_Q(S':E\mid B).
$$

Here $S'$ is the output triple. Under the joint path law $P(b,s,e)K(y\mid s)$ the chain rule gives $L=I(S:E\mid B,S')\ge 0$. Neither $I$ nor $L$ conditions on a global record.

## Both gates obey a bound from ordinary CMI

Fix an occupied $b$ and put $p=P(S\mid b)$, $q=Kp$, $u=\sqrt p$ and $v=\sqrt q$. For any orthogonal $O_b$ taking $u$ to $v$, the controlled gate $O$ satisfies

$$
\|OX-Y\|_2\le \sqrt I+\sqrt{I-L}\le 2\sqrt I .
$$

Indeed replace $P$ by $M_P=P(b)P(s\mid b)P(e\mid b)$. Then $KM_P=M_Q$, and $O\sqrt{M_P}=\sqrt{M_Q}$ column by column at fixed $b,e$. The conclusion follows by the triangle inequality and $\|\sqrt P-\sqrt{M_P}\|_2^2\le D(P\Vert M_P)=I$, with the corresponding inequality for $Q$. The distance bound follows from $-2\log z\ge 2(1-z)$ applied to $z=\sqrt{M_P/P}$ on the support of $P$.

The **plane** prescription is $O_b=1+J+J^2/(1+u^\top v)$ with $J=vu^\top-uv^\top$. This is the shortest rotation sending $u$ to $v$ and fixing the orthogonal complement of their span.

## A stronger bound for the polar gate

For each buffer word, whiten the joint law of the output and input triple,

$$
T_b=\operatorname{diag}(q)^{-1/2}K\operatorname{diag}(p)^{1/2},
\qquad T_b=U_b|T_b| .
$$

Use zero inverse on empty rows. The full orthogonal factor $U_b$ is the product of left and transposed right singular-vector matrices, including a completion on any null space. Each $T_b$ is a contraction. For example, Cauchy–Schwarz gives $|(T_b z)_y|^2\le\sum_s K(y\mid s)|z_s|^2$ on each occupied row. Since $T_b u=v$ and $T_b^\top v=u$, $U_b u=v$. Stack these maps over $b$, acting identically on each exterior column. Then

$$
\boxed{\ \|UX-Y\|_2^2\ \le\ 2L\ } .
$$

To prove this, compare the following two normalized laws on $(b,s,y,e)$,

$$
R=P(b,s,e)K(y\mid s),\qquad
R'=Q(b,y,e)\frac{K(y\mid s)p_s}{q_y}.
$$

Rows with $q_y=0$ have zero mass in both laws. The second law retains the posterior for the incoming word given $b,y$ while ignoring $e$. Thus $D(R\Vert R')=L$ and their square-root overlap is $\langle Y,TX\rangle$. The singular values of $T$ lie in $[0,1]$, so $(1-|T|)^2\le 1-|T|^2$. It follows that

$$
\begin{aligned}
\|Y-TX\|_2^2+\|(U-T)X\|_2^2
&\le \|Y-TX\|_2^2+1-\|TX\|_2^2\\
&=2-2\langle Y,TX\rangle\le D(R\Vert R')=L .
\end{aligned}
$$

The squared norm of a difference is at most twice the sum of the two squared norms. This proves the result. In particular a preserved correlation can give a large $I$ and exactly zero cost for the polar gate.

### Zeros and the implemented floor

The code replaces $p_s$ by $\max(p_s,f)$ with $f=10^{-24}$ only when computing $T_b$, then applies a final plane rotation to take $U_b u$ to the true $v$. Normalizing the floored law $\tilde p$ has no effect on $T_b$ because its output $\tilde q=K\tilde p$ is rescaled by the same factor. Empty buffers use identity.

With the modified posterior $K(y\mid s)\tilde p_s/\tilde q_y$ in $R'$, the same proof applies with $L$ increased by the buffer average of $D(p\Vert\tilde p)-D(q\Vert\tilde q)$. This increment lies between zero and $c_f=\log(1+8f)$. Applying the same estimate separately at each $b$ with a trivial exterior gives $\|U_b u-v\|_2\le\sqrt{2c_f}$. This is also the operator distance of the correcting plane rotation to identity. The implemented gate therefore has one-clock error at most $\sqrt{2(L+c_f)}+\sqrt{2c_f}$ in exact arithmetic. Finite precision is separate.

These are **one-clock estimates on exact inputs**. A telescoping sum for a fixed sequence of unitaries must evaluate each defect on the exact split trajectory. A gate fitted to the current approximate amplitude can have additional marginal error. Time splitting, tensor truncation and any earlier sign drift also matter in the measured trajectories.

## A lower bound with no symmetry constraint

The [distant-pair control](distant_pair.py) puts a fair bit at site zero and a copy flipped with probability $0.1$ at the opposite site. All remaining bits are independent and fair. The initial three-site conditional law given the remote bit $i$ is $p_i$. Every centered proper balanced window omits the opposite site on the first clock.

In the doubled basis the reduced root-state density matrix on that remote site has diagonal $1/2$ and off-diagonals $F/2$, with $F=\langle\sqrt{p_0},\sqrt{p_1}\rangle$. For the target replace $p_i$ by $Kp_i$ to obtain $F'$. Both matrices have the same eigenvectors. A unitary omitting the remote site preserves the input reduced matrix. The maximum possible overlap is the sum of the products of corresponding Schmidt coefficients. Cauchy–Schwarz bounds the contribution of each common remote eigenvector, and aligning the two local Schmidt bases saturates it. All other sites factor out, so acting on the triple already suffices to attain that maximum. Thus the **minimum signed distance over all such unitaries** is

$$
\left\|
\sqrt{\big((1+F)/2,(1-F)/2\big)}
-
\sqrt{\big((1+F')/2,(1-F')/2\big)}
\right\|_2 .
$$

It is independent of ring size. This is an obstruction for a single prescribed channel, even allowing the gate to change every buffer site. Later clocks may compensate errors. The bound does not apply to arbitrary circuits targeting just the end of an interval.
