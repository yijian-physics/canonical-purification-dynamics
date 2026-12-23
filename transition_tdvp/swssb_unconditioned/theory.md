# Ordinary Markov length for three preparations of the same ring

At each fixed finite time, the **fair product** has exponentially decaying conditional mutual information (CMI) across a buffer. The **biased edge** and **single-seed** preparations have CMI bounded away from zero as the buffer and exterior grow. The three preparations nevertheless have the same local weak limit. These statements hold for every scrambling probability $\alpha\in[0,1]$, including the estimated bulk transition near $0.44$. The proofs below concern the exact classical laws. They give no accuracy guarantee for an approximate signed amplitude after many gates.

## Geometry and dynamics

Use a periodic binary chain of $N\ge3$ sites with independent unit-rate Poisson clocks, independent also of the initial bits. The clock at $j$ acts only on sites $j-1,j,j+1$. With probability $1-\alpha$ the first two bits $(x,y)$ become $(x\oplus y,0)$. Otherwise the triple $000$ stays fixed and each other triple is resampled uniformly among nonzero triples with the same sum modulo two. This is the one-dimensional process in [Zhang, Eqs. 1–3](https://arxiv.org/html/2605.29113v1). Each clock has independent random marks that determine its updates. The full sequence of events and marks at one center is called its clock record.

Let $A$ be a contiguous interval, $B$ the $r$ sites on each side, and $E$ the **entire** remaining exterior. Assume $A$ and $E$ are nonempty. The ordinary CMI in nats is

$$
I_P(A:E\mid B)=D(P\Vert M_P),\qquad
M_P(a,z,e)=P_B(z)P(a\mid z)P(e\mid z),
$$

where $D(P\Vert Q)=\sum_x P(x)\log(P(x)/Q(x))$ is relative entropy and $z$ denotes a buffer word. No other variable is conditioned on. In the one-dimensional version of the [Markov length criterion of Sang et al., Eq. 9](https://arxiv.org/html/2507.02292v1#S2.SS2), a bound by a fixed polynomial in $N$ times $\exp(-r/\xi)$, with $\xi$ independent of $N$, suffices for finite Markov length. A nonvanishing lower bound along a family with $r$ proportional to $N$ rules it out.

Write $P_0$ for the output at time $t$ from independent fair bits. For any fixed $T<\infty$ we prove a finite-length upper bound uniform over $0\le t\le T$. We then use it to prove the opposite behavior from two edge-flip inputs. [The numerical reference](reference.py) retains all $2^N$ words, including those of zero probability. The global sign used later in the proof is an analytical identity only. No parity label is recorded during preparation, supplied to the gates, or used to measure CMI.

## Fair product input

Define $\delta=\operatorname{TV}(P_0,M_{P_0})$, with total variation equal to half the $\ell_1$ distance. We first bound $\delta$ exponentially in $r$.

### Two histories with the same observed buffer

A history comprises the initial bits and all clock records through time $t$. Its output is deterministic given this information. Draw $z$ from the output law of $B$. Conditional on that word, draw two independent histories with output $B=z$. Averaging over $z$, each history separately has the original product law of initial bits and clock records. The two histories together need not be independent after that averaging.

Call a cut between $j$ and $j+1$ **closed** if neither of those two centers has an event. No update then crosses the cut. A common closed cut is closed in both histories. We use only cuts internal to a side of the buffer, so both adjacent sites belong to that same side. In particular, a cut at the boundary of $A$ or $E$ never counts.

Suppose each side of $B$ contains a common closed cut. Pick the first such cut on each side in a fixed spatial order. Exchange the initial bits and the clock records between these cuts on the arc containing $A$, leaving the exterior arc unchanged. Every output bit in the exchanged arc is exchanged, since no update crosses its ends. Both copies still have buffer word $z$. The set of common closed cuts is unchanged, including at the two boundaries where the adjacent centers are silent in both copies.

This exchange is an involution preserving the conditional joint law. Indeed, for fixed cuts it permutes two identical product measures on the history variables, and the selection of the cuts and the common buffer observation are invariant. On the event that both cuts exist, $(A_1,E_1)$ is therefore distributed like $(A_2,E_1)$, where subscripts index histories. Before restricting to that event, the first pair together with $z$ has law $P_0$ and the second has law $M_{P_0}$. Their common part on the success event gives

$$
\delta\ \le\ \Pr(\text{at least one side has no common closed cut}).
$$

### Why common closed cuts occur

For fixed $z$ the histories are independent of each other, but observing $z$ can correlate different cuts **within** a history. The following argument first uses the marginal law of each history, then uses conditional independence on isolated intervals.

Choose a positive integer $m$ with $(1-e^{-2T})^m\le 1/16$. On each side divide the $r$ buffer sites into $K=\lfloor r/L\rfloor$ disjoint blocks of $L=2(2m+1)$ sites, ignoring any remainder. In each block pair consecutive sites. The cuts within the pairs give $m$ left candidates, one middle candidate and $m$ right candidates.

For one history a block is good if both flanks contain a closed candidate. In its **unconditional** law these candidates use disjoint clock records and each is closed with probability $e^{-2t}$. Thus the probability of a bad block is at most $2(1-e^{-2T})^m\le1/8$, independently across blocks in that history. Hoeffding's inequality bounds the probability of more than $K/4$ bad blocks by $e^{-K/32}$. A union bound over the two histories shows that, except with probability at most $2e^{-K/32}$ on this side, at least $K/2$ blocks are good in both.

Now condition on the buffer word and reveal the good-block indicators in each history. In each good block reveal only the **leftmost** closed candidate on the left flank and the **rightmost** closed candidate on the right flank. The tests that establish these choices concern the two boundary pairs and the candidates farther out. They impose no further condition between the cuts. In particular, the middle candidate lies strictly between them.

Within one history each such interval is isolated by the revealed cuts. Its two inner boundary centers are already known to be silent. The remaining initial bits and clock records inside have their product law before imposing the observed output there. The output constraint $B=z$ factors across the isolated intervals and the remainder because no update crosses a revealed cut. The interior variables are consequently independent across these intervals and across the two histories after conditioning on the revelations and $z$.

The chance that all interior centers are silent and all interior initial bits equal the corresponding bits of $z$ is at least

$$
d=(e^{-T}/2)^L>0.
$$

Indeed, at most $L$ bits and $L$ clocks are involved, and some clocks are already silent. This choice realizes the required interior output, so conditioning on that output can only increase its probability. In every block good in both histories, the middle cut is therefore closed in both with conditional probability at least $d^2$. The two isolated intervals need not coincide. They both contain that middle pair.

The probability of no common closed cut on this side is at most $2e^{-K/32}+(1-d^2)^{K/2}$. Taking a union bound over the two sides yields

$$
\delta\le 4e^{-K/32}+2e^{-d^2K/2}.
$$

### From total variation to CMI

The laws $P_0$ and $M_{P_0}$ agree on $BE$. Thus $\delta$ is the mean, over $(z,e)$, of the total variation between the two conditional laws of $A$. For distributions on $2^{|A|}$ outcomes at total variation $u$, their entropy difference in absolute value is at most $h(u)+u|A|\log 2$, where $h(u)=-u\log u-(1-u)\log(1-u)$ with $0\log0=0$. This follows by coupling them with mismatch probability $u$ and bounding the conditional entropy by the entropy of the mismatch flag plus the cost of specifying an outcome on mismatch. Averaging and using concavity gives

$$
I_{P_0}(A:E\mid B)\le h(\delta)+\delta |A|\log 2.
$$

Set $\kappa=\min(1/32,d^2/2)$. Since $\delta\le6\exp(-\kappa\lfloor r/L\rfloor)$ and $h(u)\le 2\sqrt u$, an explicit sufficient length is

$$
I_{P_0}(A:E\mid B)
\le \sqrt{6e^\kappa}\,(2+|A|\log 2)\,e^{-r/\xi_T},
\qquad \xi_T=\frac{2L}{\kappa}.
$$

This gives an upper bound on the Markov length independent of $\alpha$ and $N$. The bound can be extremely loose at large $T$. The same proof works for independent bits with both probabilities bounded below by a constant $\eta>0$, replacing $1/2$ by $\eta$ in $d$.

The interval bound also suffices for a general tripartition of the ring. Let $r=\operatorname{dist}(A,E)-1$. Enlarge $A$ by filling every gap between its components that contains no site of $E$, taking sites from $B$. This can only increase the CMI by the chain rule. Each remaining gap contains $E$ and has at least $r$ sites of the remaining buffer adjacent to each end. Expand the enlarged $A$ by the chain rule, one contiguous component at a time. For each term the conditioning set contains the two adjacent $r$-site buffers. Moving all other conditioning sites to the exterior side and including every remaining site there can only increase that term, again by the chain rule. The interval estimate applies to each term. At most $N$ terms add only a polynomial prefactor.

## Edge preparations with discarded outcomes

Start with zeros except for a seed at site zero, equal to one with probability $p$. On each edge independently, flip both endpoints with probability $1/2$. Discard the outcomes. Define $b=1-2p$ and $c=\log 2-h(p)$ for the analysis.

| Preparation | Seed probability $p$ | $b$ | $c$ in nats |
|---|---:|---:|---:|
| `fair_edges`, equivalent to independent fair bits | $1/2$ | $0$ | $0$ |
| `edges`, biased seed | $1/4$ | $1/2$ | $\log 2-h(1/4)$ |
| `seeded`, one definite initial defect | $1$ | $-1$ | $\log 2$ |

### An identity for the full law

For this proof define $H(x)=(-1)^{\sum_i x_i}$. The map from edge bits to the pattern of net vertex flips is linear over the binary field. Its kernel consists of the two constant edge strings, since zero net flips require the two incident edge bits to agree at every vertex. Its image has $2^{N-1}$ words, all with $H=+1$, and fair edge bits are uniform on that image. The seed at site zero therefore gives the initial density $2^{-N}(1+bH(x))$. A fair seed gives exactly the fair product law. One definite defect gives the original uniform-odd ensemble directly, with no measurement or postselection.

Each physical update preserves $H$. If $P_b$ denotes the output from the corresponding seed, then at every time

$$
P_b(x)=(1+bH(x))P_0(x).
$$

At finite $t$, $P_0$ is strictly positive because all clocks can remain silent. For $b=-1$ the law $P_b$ vanishes on half the words, so we take expectations on its support and use $0\log0=0$. Under $P_0$ the two signs have equal probability. Consequently

$$
D(P_b\Vert P_0)=
\frac{1+b}{2}\log(1+b)+\frac{1-b}{2}\log(1-b)
=\log 2-h(p)=c.
$$

At time zero all proper marginals agree exactly. In particular every proper buffer with nonempty $A,E$ has CMI $c$ under $P_b$. The distance to the fair canonical root stays constant throughout the dynamics, since the overlap is the $P_0$ average of $\sqrt{1+bH}$. This gives a check that uses only the two full probability vectors,

$$
\|\sqrt{P_b}-\sqrt{P_0}\|_2^2=2-\sqrt{1+b}-\sqrt{1-b}.
$$

### Marginals that omit an untouched bit

For any region $X$, write $D_X=D((P_b)_X\Vert(P_0)_X)$. A bit is untouched if none of the three clocks whose triples include it has fired through $t$. Consider an event determined only by clocks that ensures a specified bit outside $X$ is untouched. The observed output on $X$ is then independent of the value assigned to that initial bit for every fixed realization of the other inputs and clock records. The two initial laws agree after that one bit is summed out, so their conditional output laws on $X$ coincide. The same reasoning applies if the untouched bit is selected using only the clocks.

More explicitly, let $F$ be the flag that at least one of a specified list of omitted bits is untouched. Both laws give the same flag probabilities. Conditional on $F=1$ the divergence on $X$ is zero, by selecting the first untouched bit in the list. Conditional on $F=0$ it is at most $c$ by data processing, since the conditional random evolution is the same stochastic map for both initial laws and the flag is independent of their initial bits. Including the flag can only increase relative entropy. The chain rule therefore gives $D_X\le c\Pr(F=0)$.

For $X=BE$ choose one site of $A$. For $X=AB$ select the middle site of each of $\lfloor |E|/3\rfloor$ disjoint triples wholly in $E$. Their untouched events use independent clocks. We obtain

$$
D_{BE}\le c(1-e^{-3t}),\qquad
D_{AB}\le c(1-e^{-3t})^{\lfloor |E|/3\rfloor}.
$$

For an empty list the last bound is simply $c$. The same argument bounds the marginal total variation by the probability that all listed sites have been touched. For a contiguous interval $X$ with complement of length $s$,

$$
\operatorname{TV}((P_b)_X,(P_0)_X)
\le (1-e^{-3T})^{\lfloor s/3\rfloor}.
$$

Thus on every fixed window the three laws become indistinguishable as $N$ grows. The fair continuous-time law itself has a local weak limit on the infinite line. To see this, couple the initial bits and clock records inside a growing interval. For an exterior influence to reach $X$ it must follow a time-ordered chain of updates, advancing by at most two sites per event. A backwards path of $k$ events from $X$ has at most $|X|9^k$ choices of centers and predecessor sites. For any fixed choices the expected number of ordered event tuples is at most $T^k/k!$ by the Poisson factorial moments, also for repeated centers. The resulting bound $|X|(9T)^k/k!$ tends to zero as the required path length grows. All three inputs therefore give the same local weak limit at fixed finite time.

### CMI lower bound

Expanding the logarithm in the definition of conditional mutual information yields the exact identity

$$
I_{P_b}(A:E\mid B)=
c-D_{AB}-D_{BE}+D_B+
\mathbb E_{P_b}\log\frac{P_0}{M_{P_0}}.
$$

We only need to control the negative contribution to the final expectation. Indeed $P_b\le(1+|b|)P_0$ and $\log u\le u-1$ give

$$
\begin{aligned}
\sum_{x:P_0(x)<M_{P_0}(x)} P_b(x)\log\frac{M_{P_0}(x)}{P_0(x)}
&\le (1+|b|)\sum_{x:P_0(x)<M_{P_0}(x)}(M_{P_0}(x)-P_0(x))\\
&=(1+|b|)\delta .
\end{aligned}
$$

Using $D_B\ge 0$ and the bounds above,

$$
I_{P_b}(A:E\mid B)\ge
c\,e^{-3T}-c(1-e^{-3T})^{\lfloor |E|/3\rfloor}-(1+|b|)\delta
\qquad (0\le t\le T).
$$

Fix $A$ and take $N=|A|+4r$, so $|E|=2r$. The two subtracted terms vanish exponentially in $r$. For both $b=1/2$ and $b=-1$ the limit inferior is at least $c e^{-3T}>0$. Thus the **full-exterior ring criterion** gives divergent ordinary Markov length in both cases at every fixed finite time. This distinction disappears if one first takes the local weak limit on fixed windows, which discards the constraint visible only when the entire ring is retained.

## Interpretation for the lift

The same arguments cover exact split-channel prefixes whenever each center has total Poisson exposure at most $T$. Draw independent records for the prescribed visits to each center and apply them in the scheduled order. A closed cut still disconnects the evolution, and the bounds use only lower bounds on the probabilities of silence.

At $\alpha=1$ every local scramble preserves all three preparations. Their CMIs remain equal to the corresponding $c$, while the identity is an exact lift in every case. The contrast also has a one-gate explanation away from stationarity.

### Reweighting a single local gate

Let $W$ be a proper interval containing the physical update $K$ and the whole gate $U$, including any controls. Use the **same** unitary $U$ on both inputs. Suppose it has no matrix elements between distinct connected components of the physical kernel on $W$, with edges given by nonzero transitions in either direction. Every component has constant $H_W(w)=(-1)^{\sum_{i\in W}w_i}$. Thus $U$ commutes with multiplication by $\sqrt{1+bH}$ on the full ring. This property can follow from the local kernel alone. For example, with a strictly positive local input $p$ and invertible $K$, the orthogonal polar factor of $\operatorname{diag}(Kp)^{-1/2}K\operatorname{diag}(p)^{1/2}$ preserves the kernel components automatically. The fit need never identify the components or read a global label. A rotation fitted only to map one vector to another need not have this property.

Define the signed one-gate residual $R(P)=U\sqrt P-\sqrt{KP}$. Since the physical update preserves $H$ as well,

$$
R(P_b)=\sqrt{1+bH}\,R(P_0),\qquad
\|R(P_b)\|_2^2-\|R(P_0)\|_2^2=b\sum_x H(x)|R(P_0)(x)|^2 .
$$

At time zero the proper-window marginals are identical, so any deterministic fit from that window selects the same gate. The fair input factors across $W$ and its complement. Its residual factors with the unchanged fair exterior root, and the exterior sign averages to zero. The two squared errors are therefore **exactly equal** for any such component-preserving gate, including with the definite seed.

For a single gate on exact roots at a later bounded time, take $A=W$ and place an additional collar $B$ around it **only in the proof**. Put $Q=M_{P_0}$, so $\delta=\operatorname{TV}(P_0,Q)$. Unitarity, contraction of total variation by $K$, and $\|\sqrt P-\sqrt Q\|_2^2\le 2\operatorname{TV}(P,Q)$ give $\|R(P_0)-R(Q)\|_2\le 2\sqrt{2\delta}$. Each residual has norm at most two, so replacing $P_0$ by $Q$ in the signed sum costs at most $8|b|\sqrt{2\delta}$.

Under $Q$, the residual for a buffer word $z$ factors as $\sqrt{P_0(z,e)}\,R(P_0(W\mid z))(w)$, with the last residual computed on $W$ alone. The sum over $w$ of its squared local residual weighted by $H_W(w)$ has absolute value at most four. The remaining signed exterior weights obey

$$
|b|\sum_z\left|\sum_e H_E(e)P_0(z,e)\right|
\le \|(P_b)_{WB}-(P_0)_{WB}\|_1 ,
$$

by summing the identity $P_b-P_0=bHP_0$ over $e$ first and applying the triangle inequality over $w$. The untouched-bit estimate therefore gives

$$
\left|\|R(P_b)\|_2^2-\|R(P_0)\|_2^2\right|
\le 8|b|\sqrt{2\delta}+8(1-e^{-3T})^{\lfloor |E|/3\rfloor}.
$$

For fixed $W$, the difference vanishes as the collar and exterior grow. Separately fitted gates have the same limiting conclusion if they preserve components and converge to one another in operator norm, for example by continuity at a common limiting local law. These are one-gate statements on exact physical roots. They do not bound a feedback trajectory with existing sign errors, compression, or a time horizon growing with $N$.
