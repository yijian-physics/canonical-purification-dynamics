# A Wick test for a linear combination of the Majoranas

The [X run](notes_xstrings.md) computes these quantities automatically. The output xwick.csv compares three normalized four-point functions in the same geometry as xfour.csv.

Define C_j=(A_j+B_j)/√2 where A_j,B_j are the Jordan–Wigner operators in [the string conventions](notes_xstrings.md), and V=Y⊗Z. Then −i C_i C_j=(T_i−V_i)D(i+1,j)(T_j+V_j)/2, with i<j. With real state amplitudes, the expectation F_ij=⟨−i C_i C_j⟩ equals (⟨M(i,j)⟩+⟨U(i,j)⟩)/2. The full four-point function is contracted with complex tensors, retaining terms with two imaginary matrix factors from different pairs. The resulting expectation is real by Hermiticity.

* ratio is ⟨(−i C_i C_j)(−i C_k C_l)⟩/(F_ij F_kl).
* wick uses 1+(F_il F_jk−F_ik F_jl)/(F_ij F_kl) with all measured F.
* ref uses that same Wick expression with exact Ising F_ij=(g_ij−g_ji)/2.

The test compares a few four-point functions to Gaussian factorization at separated points. It does not determine the short-distance state or prove a quadratic Hamiltonian.
