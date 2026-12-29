# Mathematical Specification: `banknet-rs`

**Interbank Systemic Contagion: Maximum-Entropy RAS, Minimum-Density Reconstruction, Linear/Nonlinear DebtRank, Rogers–Veraart Clearing with Bankruptcy Costs, and Greenwood–Landier–Thesmar Fire-Sale Cascades**

All algorithms in `banknet-rs` operate in strict IEEE-754 double precision (`f64`), use pure Rust standard library primitives with zero external dependencies, and target an absolute/relative parity tolerance of $10^{-10}$ against independent high-precision reference implementations.

---

## 1. Global Notation, Balance-Sheet Identities, and Matrix Orientation

Let $\mathcal{N} = \{1, \dots, N\}$ ($N \ge 2$) denote a financial system of $N$ banks. To eliminate transpose ambiguity across the four foundational papers, `banknet-rs` enforces one canonical matrix orientation throughout the entire library:

| Symbol | Dimension | Canonical Definition |
|---|---|---|
| $X$ | $N \times N$ | **Bilateral claims (exposure) matrix**: $X_{ij} \ge 0$ is the nominal claim of bank $i$ (lender / creditor) on bank $j$ (borrower / debtor), with $X_{ii} = 0$. |
| $L = X^\top$ | $N \times N$ | **Bilateral nominal liabilities matrix**: $L_{ij} = X_{ji} \ge 0$ is the nominal payment obligation that bank $i$ owes to bank $j$, with $L_{ii} = 0$. |
| $a \in \mathbb{R}_{\ge 0}^N$ | $N \times 1$ | **Interbank asset marginals** (row sums of $X$): $a_i = \sum_{j=1}^N X_{ij}$. |
| $l \in \mathbb{R}_{\ge 0}^N$ | $N \times 1$ | **Interbank liability marginals** (column sums of $X$, row sums of $L$): $l_j = \sum_{i=1}^N X_{ij} = \sum_{i=1}^N L_{ji} = \bar{p}_j$. |
| $Z$ | scalar | Total interbank volume: $Z = \sum_{i=1}^N a_i = \sum_{j=1}^N l_j > 0$. |
| $e_i^A, e_i^L$ | $N \times 1$ | Non-interbank (external) assets $e_i^A \ge 0$ and external liabilities $e_i^L \ge 0$ of bank $i$. |
| $A_i, D_i, E_i$ | $N \times 1$ | Total assets $A_i = a_i + e_i^A$, total debt $D_i = l_i + e_i^L$, and book / Tier 1 equity $E_i = A_i - D_i$. |
| $b_i$ | $N \times 1$ | Debt-to-equity leverage: $b_i = D_i / E_i = A_i / E_i - 1 \ge 0$ (for $E_i > 0$). |

### Cross-Model Orientation Mapping

1. **RAS & MinDens Reconstruction** operate directly on $X$ with row sums $X\mathbf{1} = a$, column sums $X^\top \mathbf{1} = l$, and $\operatorname{diag}(X) = \mathbf{0}$.
2. **DebtRank (Battiston et al. 2012; Bardoscia et al. 2015)** uses $X_{ij}$ (lender $i$'s claim on borrower $j$) to build the interbank leverage matrix $\Lambda_{ij} = X_{ij} / E_i$; distress in borrower $j$ hits lender $i$ via row $i$ of $\Lambda$.
3. **Rogers–Veraart (2013) Clearing** uses $L = X^\top$ (obligations owed by $i$ to $j$), total obligations $\bar{p}_i = \sum_j L_{ij} = l_i$, and relative liabilities $\Pi_{ij} = L_{ij} / \bar{p}_i$; interbank inflows to bank $i$ are $(\Pi^\top p)_i = \sum_j \Pi_{ji} p_j$.
4. **Greenwood–Landier–Thesmar (2015) Fire Sales** uses the bank-by-asset portfolio weight matrix $M \in \mathbb{R}_{\ge 0}^{N \times K}$ where $M_{ik} = X_{ik}^{\text{port}} / A_i$ is bank $i$'s portfolio weight in illiquid asset class $k \in \{1, \dots, K\}$ with $\sum_{k=1}^K M_{ik} \le 1$.

---

## 2. Interbank Matrix Reconstruction from Marginals

### 2.1 Zero-Diagonal Transportation Polytope and Feasibility Conditions

Given interbank asset marginals $a \in \mathbb{R}_{\ge 0}^N$ and liability marginals $l \in \mathbb{R}_{\ge 0}^N$, define the zero-diagonal transportation polytope:

$$\mathcal{T}_0(a, l) = \left\{ X \in \mathbb{R}_{\ge 0}^{N \times N} : X \mathbf{1} = a,\; X^\top \mathbf{1} = l,\; X_{ii} = 0\;\forall i \in \mathcal{N} \right\}.$$

**Theorem 2.1 (Existence of Zero-Diagonal Matrix — Max-Flow/Min-Cut Criterion).**
Let $a, l \in \mathbb{R}_{\ge 0}^N$ satisfy $\sum_{i=1}^N a_i = \sum_{j=1}^N l_j = Z$. Then $\mathcal{T}_0(a, l) \neq \emptyset$ if and only if:

$$a_i + l_i \le Z \qquad \forall i \in \{1, \dots, N\}.$$

*Proof sketch.* Necessity follows from $a_i = \sum_{j \neq i} X_{ij} \le \sum_{j \neq i} l_j = Z - l_i$. Sufficiency follows by applying the Max-Flow Min-Cut theorem to the bipartite flow network on $K_{N,N} \setminus \{(i,i)\}$ with source capacities $a_i$, sink capacities $l_j$, and infinite capacity on all off-diagonal arcs $(i, j)$, $i \neq j$. Any finite-capacity $(s, t)$-cut $(S \cup \{s\}, T \cup \{t\})$ with no off-diagonal arc from $S$ to $T$ satisfies either $S = \emptyset$, $T = \emptyset$, or $S = T = \{i\}$ for a single $i$; the cut capacity in the third case is $(Z - a_i) + (Z - l_i) = 2Z - (a_i + l_i) \ge Z \iff a_i + l_i \le Z$. $\square$

**Strict Interior and Boundary Cases:**
- If $a_i > 0$, $l_i > 0$, and $a_i + l_i < Z$ for all $i$ (with $N \ge 3$), then $\mathcal{T}_0(a, l)$ contains a strictly positive off-diagonal matrix ($X_{ij} > 0\;\forall i \neq j$).
- If $a_k + l_k = Z$ for some bank $k$, then every $X \in \mathcal{T}_0(a, l)$ is forced onto a star boundary: $X_{ij} = 0$ for all $i \neq k, j \neq k$, and $X_{kj} = l_j$ ($j \neq k$), $X_{ik} = a_i$ ($i \neq k$).
- If $N = 2$ and $a_1 = l_2$, $a_2 = l_1$, the polytope is a singleton: $X_{12} = a_1$, $X_{21} = a_2$, $X_{11} = X_{22} = 0$.
- For a general sparsity mask $\mathcal{E} \subseteq \{(i,j) : i \neq j\}$, existence of $X > 0$ on $\mathcal{E}$ requires total support (Sinkhorn 1967; Brualdi 1968).

---

### 2.2 Maximum-Entropy Reconstruction: RAS / Sinkhorn–Knopp Algorithm

Following Upper & Worms (2004), Bacharach (1965), and Sinkhorn (1967), the Maximum-Entropy (minimum Kullback–Leibler divergence / I-projection) bilateral matrix given a nonnegative prior $P \in \mathbb{R}_{\ge 0}^{N \times N}$ with support $\mathcal{E} = \{(i, j) : i \neq j, P_{ij} > 0\}$ solves the strictly convex program:

$$\min_{X \in \mathcal{T}_0(a, l),\; \operatorname{supp}(X) \subseteq \mathcal{E}} \; D_{\text{KL}}(X \,\|\, P) = \sum_{(i, j) \in \mathcal{E}} \left[ X_{ij} \ln\!\left(\frac{X_{ij}}{P_{ij}}\right) - X_{ij} + P_{ij} \right].$$

**Prior Invariance Lemma.** When $\mathcal{E} = \{(i, j) : i \neq j\}$, the uniform off-diagonal prior $P_{ij} = \mathbb{1}_{i \neq j}$ and the independence prior $P_{ij} = (a_i l_j / Z) \mathbb{1}_{i \neq j}$ yield the **exact same unique minimizer** $X^*$, because the multiplicative factors $a_i$ and $l_j$ are absorbed identically into the row and column Lagrange multipliers.

#### Dual Formulation, Gradient, and Hessian

Introducing dual potentials $f \in \mathbb{R}^N$ (row multipliers) and $g \in \mathbb{R}^N$ (column multipliers), the KKT first-order optimality conditions give the multiplicative scaling form:

$$X_{ij}(f, g) = P_{ij} \exp(f_i + g_j) = u_i P_{ij} v_j, \qquad u_i = e^{f_i},\; v_j = e^{g_j}, \quad (i,j) \in \mathcal{E}.$$

The unconstrained strictly convex (up to the 1D gauge shift $(f + c\mathbf{1}, g - c\mathbf{1})$) dual objective is:

$$\mathcal{D}(f, g) = \sum_{(i, j) \in \mathcal{E}} P_{ij} e^{f_i + g_j} - \sum_{i=1}^N a_i f_i - \sum_{j=1}^N l_j g_j.$$

Its exact gradient and $2N \times 2N$ symmetric positive semidefinite Hessian are:

$$\nabla_f \mathcal{D}(f, g) = X(f, g)\mathbf{1} - a, \qquad \nabla_g \mathcal{D}(f, g) = X(f, g)^\top \mathbf{1} - l,$$

$$H(f, g) = \nabla^2 \mathcal{D}(f, g) = \begin{pmatrix} \operatorname{diag}\!\bigl(X(f,g)\mathbf{1}\bigr) & X(f,g) \\ X(f,g)^\top & \operatorname{diag}\!\bigl(X(f,g)^\top\mathbf{1}\bigr) \end{pmatrix}.$$

Pinning one gauge coordinate (e.g., $g_N = 0$) on a connected bipartite support renders the reduced $(2N-1) \times (2N-1)$ Hessian strictly positive definite.

#### Log-Domain Stabilized Sinkhorn–Knopp (RAS) Algorithm

In empirical FDIC banking systems, bank sizes span more than $10^6\times$ (money-center banks vs. small community banks), where raw multiplicative scaling $u_i P_{ij} v_j$ risks IEEE-754 underflow/overflow. `banknet-rs` provides both standard multiplicative RAS and **log-domain stabilized Sinkhorn–Knopp** (default):

Let $\mathcal{I}_+ = \{i : a_i > 0\}$, $\mathcal{J}_+ = \{j : l_j > 0\}$, and $\pi_{ij} = \ln P_{ij}$ for $(i,j) \in \mathcal{E}$. Initialize $f_i^{(0)} = 0$ ($i \in \mathcal{I}_+$), $g_j^{(0)} = 0$ ($j \in \mathcal{J}_+$). At iteration $k = 0, 1, \dots$:

1. **Row normalization (log-domain):** for each $i \in \mathcal{I}_+$,
   $$f_i^{(k+1)} = \ln a_i - \operatorname{lse}_{j \in \mathcal{J}_+:\, (i,j) \in \mathcal{E}}\!\left(\pi_{ij} + g_j^{(k)}\right),$$
   where $\operatorname{lse}(z_1, \dots, z_m) = m^* + \ln\!\sum_{r=1}^m \exp(z_r - m^*)$, $m^* = \max_r z_r$.
2. **Column normalization (log-domain):** for each $j \in \mathcal{J}_+$,
   $$g_j^{(k+1)} = \ln l_j - \operatorname{lse}_{i \in \mathcal{I}_+:\, (i,j) \in \mathcal{E}}\!\left(\pi_{ij} + f_i^{(k+1)}\right).$$
3. **Gauge centering** (prevents drift of $f_i \to +\infty, g_j \to -\infty$): subtract $\bar{g} = |\mathcal{J}_+|^{-1} \sum_{j \in \mathcal{J}_+} g_j^{(k+1)}$ from $g^{(k+1)}$ and add $\bar{g}$ to $f^{(k+1)}$.
4. **Convergence test:** form $X_{ij}^{(k+1)} = \exp(\pi_{ij} + f_i^{(k+1)} + g_j^{(k+1)})$ and compute Kahan/Neumaier-compensated marginal residuals:
   $$r_{\text{row}}^{(k+1)} = \max_{i} \left|\sum_{j=1}^N X_{ij}^{(k+1)} - a_i\right|, \qquad r_{\text{col}}^{(k+1)} = \max_{j} \left|\sum_{i=1}^N X_{ij}^{(k+1)} - l_j\right|.$$
   Terminate when $\max(r_{\text{row}}, r_{\text{col}}) \le \varepsilon_{\text{abs}} + \varepsilon_{\text{rel}} \max(\|a\|_\infty, \|l\|_\infty)$ (default $\varepsilon_{\text{abs}} = \varepsilon_{\text{rel}} = 10^{-12}$, strictly tighter than the $10^{-10}$ parity target).

#### Convergence, Edge Cases, and Complexity
- **Linear Convergence:** By Birkhoff's contraction theorem in Hilbert's projective metric, Sinkhorn–Knopp converges geometrically whenever $X^*$ lies in the strict interior ($a_i + l_i < Z$). Near a boundary ($a_k + l_k \to Z$), contraction slows; the algorithm detects exact boundary equality $a_k + l_k = Z$ analytically and resolves the forced star entries directly before iterating on any remaining subblock.
- **Zero Marginals:** Any row with $a_i = 0$ or column with $l_j = 0$ has $X_{i,\cdot} = 0$ or $X_{\cdot,j} = 0$ identically and is excluded from the active set $\mathcal{I}_+, \mathcal{J}_+$.
- **Complexity:** $O(K_{\text{iter}} N^2)$ floating-point operations and $O(N^2)$ memory.

---

### 2.3 Minimum-Density Reconstruction: Anand, Craig & von Peter (2015, JBF)

Maximum-Entropy RAS produces a nearly complete graph ($|E| = N(N-1)$ for positive marginals), artificially dispersing exposures and understating systemic contagion. Anand, Craig & von Peter (2015) model fixed link-maintenance costs $c > 0$ per bilateral credit relationship, yielding the **Minimum-Density (MinDens)** problem:

$$\min_{X \in \mathcal{T}_0(a, l)} \; c \sum_{i=1}^N \sum_{j=1}^N \mathbb{1}(X_{ij} > 0).$$

**Polytope Sparsity Bounds.** Finding the exact global minimum over $\mathcal{T}_0(a, l)$ is NP-hard (reduction from the Partition / Subset-Sum problem). Every basic feasible solution (extreme point) of the transportation polytope with $|\mathcal{I}_+|$ active lenders and $|\mathcal{J}_+|$ active borrowers is acyclic (a spanning forest of the bipartite graph) and therefore satisfies:

$$\max(|\mathcal{I}_+|, |\mathcal{J}_+|) \le |E(X)| \le |\mathcal{I}_+| + |\mathcal{J}_+| - 1 \le 2N - 1$$

(and at most $2N - 2$ whenever at least one connected component closes or $|\mathcal{I}_+|, |\mathcal{J}_+| \le N$).

#### Information-Theoretic Objective and Dissortative Prior

Anand, Craig & von Peter (2015, Section 3) combine link sparsity, marginal-matching deviations, and empirical core–periphery dissortativity into the objective function:

$$V(X) = c \sum_{i=1}^N \sum_{j=1}^N \mathbb{1}(X_{ij} > 0) + \sum_{i=1}^N \Bigl[\alpha_i\, \bigl(AD_i(X)\bigr)^2 + \delta_i\, \bigl(LD_i(X)\bigr)^2\Bigr],$$

where $AD_i(X) = a_i - \sum_{j=1}^N X_{ij} \ge 0$ and $LD_j(X) = l_j - \sum_{i=1}^N X_{ij} \ge 0$ are the remaining asset and liability deficits, and $\alpha_i, \delta_i > 0$ are deficit penalty weights. The Gibbs–Boltzmann target distribution over feasible networks is:

$$\mathbb{P}(X) \propto \exp\!\bigl(-\theta\, V(X)\bigr) \prod_{(i,j):\, X_{ij} > 0} Q_{ij},$$

where $\theta > 0$ is the inverse temperature and $Q_{ij}$ is the **dissortative matching propensity** (Anand et al. 2015, Eq. 6):

$$Q_{ij}(AD, LD) = \begin{cases} \max\!\left(\dfrac{AD_i}{LD_j},\; \dfrac{LD_j}{AD_i}\right) & \text{if } i \neq j,\; AD_i > 0,\; LD_j > 0, \\[8pt] 0 & \text{otherwise.} \end{cases}$$

High $Q_{ij}$ pairs small peripheral banks with large money-center core banks, exhausting the peripheral bank's entire marginal in a single link and reproducing empirical core–periphery topology.

#### Constructive Algorithm + Exact Zero-Diagonal Augmenting Rewiring

1. **Initialization:** Set $X = 0$, $AD = a$, $LD = l$.
2. **Iterative Link Allocation:** While active deficits remain with at least one valid off-diagonal pair $(i, j)$ ($i \neq j$, $AD_i > 0$, $LD_j > 0$):
   - Compute $Q_{ij} = \max(AD_i / LD_j, LD_j / AD_i)$ over eligible pairs.
   - **Deterministic Greedy Mode:** select $(i^*, j^*) = \arg\max_{(i,j)} Q_{ij}$ (with deterministic lexicographic tie-breaking by $(i, j)$).
   - **Stochastic Gibbs Mode (Anand et al. 2015):** draw $(i^*, j^*)$ with probability proportional to $Q_{ij}^\gamma$ (using numerically stable log-domain weights $\gamma \ln Q_{ij}$ via `log_sum_exp` when $\gamma > 0$), with optional uniform exploration probability $\epsilon_{\text{explore}} \in [0, 1)$.
   - Allocate maximal feasible bilateral flow:
     $$\Delta = \min(AD_{i^*}, LD_{j^*}), \qquad X_{i^* j^*} \leftarrow X_{i^* j^*} + \Delta, \quad AD_{i^*} \leftarrow AD_{i^*} - \Delta, \quad LD_{j^*} \leftarrow LD_{j^*} - \Delta.$$
3. **Lemma 2.2 (Exact Zero-Diagonal Augmenting Rewiring).**
   If iteration stops with a residual self-loop impasse—i.e., a unique bank $k$ has $AD_k = LD_k = r > 0$ while $AD_m = LD_m = 0$ for all $m \neq k$—then by Theorem 2.1 ($a_k + l_k \le Z$), the total weight on off-$k$ edges satisfies $\sum_{u \neq k,\, v \neq k} X_{uv} \ge r$. Selecting any existing edge $(u, v)$ with $u \neq k, v \neq k, X_{uv} > 0$ and setting $\delta = \min(r, X_{uv})$:
   $$X_{uv} \leftarrow X_{uv} - \delta, \quad X_{uk} \leftarrow X_{uk} + \delta, \quad X_{kv} \leftarrow X_{kv} + \delta, \quad AD_k \leftarrow AD_k - \delta, \quad LD_k \leftarrow LD_k - \delta$$
   strictly reduces $r$ while preserving all other marginals and maintaining $X_{ii} = 0$ identically. Repeating until $r = 0$ yields an exact member of $\mathcal{T}_0(a, l)$ to machine precision ($\le 10^{-12}$).
4. **Phase B — Marginal-Preserving 4-Cycle Link-Reduction & Simulated Annealing Refinement:**
   For any feasible matrix $X \in \mathcal{T}_0(a, l)$, consider an alternating 4-cycle $(i_1, j_1), (i_2, j_2) \in E(X)$ with $i_1 \neq i_2$, $j_1 \neq j_2$, $i_1 \neq j_2$, $i_2 \neq j_1$. Transferring $\delta = \min(X_{i_1 j_1}, X_{i_2 j_2})$ via:
   $$X'_{i_1 j_1} = X_{i_1 j_1} - \delta, \quad X'_{i_2 j_2} = X_{i_2 j_2} - \delta, \quad X'_{i_1 j_2} = X_{i_1 j_2} + \delta, \quad X'_{i_2 j_1} = X_{i_2 j_1} + \delta$$
   preserves $X' \in \mathcal{T}_0(a, l)$ identically and strictly decreases $|E(X)|$ by $1$ or $2$ whenever $(i_1, j_2)$ and $(i_2, j_1)$ are already active (or when $X_{i_1 j_1} = X_{i_2 j_2}$). A Metropolis–Hastings simulated annealing pass accepts candidate swaps with probability $\min\!\bigl(1, \exp(-\theta_t [V(X') - V(X)])\bigr)$ under cooling schedule $\theta_t$, returning the lowest-objective sparse matrix $X^*$ (and optional ensemble summaries across $M$ independent stochastic draws, parallelized via `std::thread::scope`).

#### Complexity
- Single deterministic/stochastic draw: at most $2N$ allocations, $O(N^2)$ worst-case time, $O(N^2)$ memory.
- $M$-draw ensemble + $T_{\text{SA}}$ refinement steps across $P$ CPU cores: $O\bigl((M N^2 + M T_{\text{SA}})/P\bigr)$ wall-clock time.

---

## 3. Linear and Nonlinear DebtRank

### 3.1 Interbank Leverage Matrix and Economic Value Weights

Given claims matrix $X \in \mathbb{R}_{\ge 0}^{N \times N}$ ($X_{ii} = 0$) and initial equity vector $E \in \mathbb{R}^N$:

- **Uncapped Interbank Leverage Matrix** (Bardoscia et al. 2015):
  $$\Lambda_{ij} = \begin{cases} \dfrac{X_{ij}}{E_i} & \text{if } E_i > 0, \\ 0 & \text{if } E_i \le 0. \end{cases}$$
- **Capped Impact Matrix** (Battiston et al. 2012):
  $$W_{ij} = \min(1, \Lambda_{ij}) = \begin{cases} \min\!\left(1, \dfrac{X_{ij}}{E_i}\right) & \text{if } E_i > 0, \\ 0 & \text{if } E_i \le 0. \end{cases}$$
- **Economic Value Weights** $v \in \mathbb{R}_{\ge 0}^N$ with $\sum_{i=1}^N v_i = 1$:
  - Interbank assets (Battiston et al. 2012 default): $v_i = a_i / \sum_{k=1}^N a_k$.
  - Total assets: $v_i = A_i / \sum_{k=1}^N A_k$.
  - Initial equity: $v_i = \max(0, E_i) / \sum_{k=1}^N \max(0, E_k)$.
  - Uniform: $v_i = 1 / N$.
  - Custom user-supplied nonnegative vector normalized to sum to 1.

Given an initial fractional equity shock $\psi \in [0, 1]^N$ (with any bank having $E_i \le 0$ forced to $h_i(0) = 1$), the **aggregate DebtRank** (net contagion excluding the initial shock) and **total final distress** are:

$$R(\psi) = \sum_{i=1}^N \bigl(h_i^* - h_i(0)\bigr)\, v_i, \qquad H(\psi) = \sum_{i=1}^N h_i^*\, v_i,$$

where $h^* = \lim_{t \to \infty} h(t) \in [0, 1]^N$.

---

### 3.2 Original Single-Pass DebtRank (Battiston et al., 2012, Sci Rep)

Each node $i$ carries a continuous distress level $h_i(t) \in [0, 1]$ and discrete state $s_i(t) \in \{U, D, I\}$ (Undistressed, Distressed, Inactive):

- **Initialization ($t = 0$):**
  $$h_i(0) = \psi_i \in [0, 1], \qquad s_i(0) = \begin{cases} D & \text{if } h_i(0) > 0, \\ U & \text{if } h_i(0) = 0. \end{cases}$$
- **Transition ($t \ge 1$):**
  $$h_i(t) = \min\!\left(1,\; h_i(t-1) + \sum_{j:\, s_j(t-1) = D} W_{ij}\, h_j(t-1)\right),$$
  $$s_i(t) = \begin{cases} D & \text{if } h_i(t) > 0 \text{ and } s_i(t-1) = U, \\ I & \text{if } s_i(t-1) = D, \\ s_i(t-1) & \text{otherwise.} \end{cases}$$
- **Termination:** Stops at the first $T \le N$ such that $\{j : s_j(T) = D\} = \emptyset$. Every node transitions $U \to D \to I$ at most once, so termination in at most $N + 1$ steps is guaranteed and cycles are explicitly excluded.

---

### 3.3 Linear Cyclic DebtRank (Bardoscia et al., 2015, PLoS ONE)

Removing the single-pass Inactive restriction, Bardoscia et al. (2015) derive DebtRank microscopically from continuous mark-to-market balance-sheet revaluation of interbank claims. Defining fractional equity loss $h_i(t) = \bigl(E_i(0) - E_i(t)\bigr) / E_i(0) \in [0, 1]$, with boundary condition $h_i(-1) = 0$ and $h_i(0) = \psi_i$:

$$h_i(t+1) = \min\!\left(1,\; h_i(t) + \sum_{j=1}^N \Lambda_{ij}\, \bigl(h_j(t) - h_j(t-1)\bigr)\right), \qquad t \ge 0.$$

**Proposition 3.1 (Exact Telescoping Equivalence and Drift-Free Fixed-Point Map).**
For any $\Lambda \in \mathbb{R}_{\ge 0}^{N \times N}$, $h(0) \in [0, 1]^N$, and any non-decreasing function $p: [0, 1] \to [0, 1]$ with $p(0) = 0$, the incremental recurrence

$$h_i(t+1) = \min\!\left(1,\; h_i(t) + \sum_{j=1}^N \Lambda_{ij}\, \bigl(p(h_j(t)) - p(h_j(t-1))\bigr)\right), \quad h(-1) = \mathbf{0}$$

produces the **exact same sequence** $\{h(t)\}_{t \ge 0}$ as the monotone operator iteration:

$$h_i(t+1) = T_i\bigl(h(t)\bigr) \equiv \min\!\left(1,\; h_i(0) + \sum_{j=1}^N \Lambda_{ij}\, p\bigl(h_j(t)\bigr)\right).$$

*Proof.* By induction on $t$. At $t = 0$, $p(h_j(-1)) = p(0) = 0$, so both expressions equal $\min(1, h_i(0) + \sum_j \Lambda_{ij} p(h_j(0)))$ and $h(1) \ge h(0)$. Assume equality through step $t$ and $h(t) \ge h(t-1)$. If $h_i(t) < 1$, then $h_i(t) = h_i(0) + \sum_j \Lambda_{ij} p(h_j(t-1))$, so adding $\sum_j \Lambda_{ij}(p(h_j(t)) - p(h_j(t-1)))$ cancels $p(h_j(t-1))$ identically. If $h_i(t) = 1$, then monotonicity of $p$ and $h(t) \ge h(t-1)$ implies $p(h_j(t)) \ge p(h_j(t-1))$, so both formulas yield $\min(1, \ge 1) = 1$. $\square$

Evaluating $T(h(t))$ directly (using Kahan/Neumaier summation for $\sum_j \Lambda_{ij} p(h_j(t))$) eliminates cumulative floating-point cancellation error across iterations while remaining algebraically identical at every step $t$.

#### Spectral Stability, Leontief Closed Form, and Continuous-Time ODE Limit

- **Monotone Convergence:** Because $T: [0, 1]^N \to [0, 1]^N$ is order-preserving on the compact lattice $[0, 1]^N$ and $h(0) \le T(h(0))$, the sequence $h(0) \le h(1) \le \dots \le \mathbf{1}$ converges monotonically to the **least fixed point** $h^* \in [0, 1]^N$ of $T$, regardless of $\rho(\Lambda)$.
- **Asymptotic Stability Criterion (Bardoscia et al. 2015, Theorem 1):** Define the spectral radius $\rho(\Lambda) = \max_k |\lambda_k(\Lambda)|$ (Perron–Frobenius dominant eigenvalue since $\Lambda \ge 0$). For infinitesimal shocks $h(0)$ in the unsaturated interior:
  - If $\rho(\Lambda) < 1$, the unconstrained Leontief inverse exists and gives the exact fixed point:
    $$h^* = (I_N - \Lambda)^{-1} h(0) = \sum_{k=0}^\infty \Lambda^k h(0)$$
    whenever $(I_N - \Lambda)^{-1} h(0) \le \mathbf{1}$.
  - If $\rho(\Lambda) \ge 1$, arbitrarily small shocks aligned with the Perron–Frobenius eigenvector amplify until at least one bank saturates at default ($h_i^* = 1$).
- **Local Sensitivity (Jacobian):** Partitioning at the fixed point into unsaturated banks $\mathcal{U} = \{i : h_i^* < 1\}$ and defaulted banks $\mathcal{D} = \{i : h_i^* = 1\}$:
  $$\frac{\partial h_{\mathcal{U}}^*}{\partial h_{\mathcal{U}}(0)} = \bigl(I_{|\mathcal{U}|} - \Lambda_{\mathcal{U}\mathcal{U}}\bigr)^{-1}.$$
- **Continuous-Time Projected ODE Interpretation:** The discrete iteration $h(t+1) = T(h(t))$ is the unit-step forward Euler discretization of the projected dynamical system $\dot{h}(\tau) = \min(\mathbf{1}, h(0) + \Lambda h(\tau)) - h(\tau)$, sharing the exact same fixed-point set $\{h^* : T(h^*) = h^*\}$.

---

### 3.4 Nonlinear DebtRank (Bardoscia et al., 2015, 2016)

In general distress propagation, the fractional write-down $p(h_j) \in [0, 1]$ applied to claims against borrower $j$ is a nonlinear non-decreasing function of borrower $j$'s equity loss $h_j$, satisfying $p(0) = 0$ and $p(1) = 1$:

$$h_i(t+1) = \min\!\left(1,\; h_i(0) + \sum_{j=1}^N \Lambda_{ij}\, p\bigl(h_j(t)\bigr)\right).$$

`banknet-rs` supports four valuation degradation families:

| Family | Formula $p(h)$ | Derivative $p'(h)$ | Special Limiting Cases |
|---|---|---|---|
| **Linear** | $h$ | $1$ | Bardoscia et al. (2015) linear DebtRank |
| **Exponential ($\alpha \ge 0$)** (Bardoscia et al. 2016) | $h \exp\!\bigl(\alpha(h - 1)\bigr)$ | $(1 + \alpha h)\exp\!\bigl(\alpha(h - 1)\bigr)$ | $\alpha = 0 \Rightarrow$ Linear; $\alpha \to \infty \Rightarrow$ Furfine default-only |
| **Power-Law ($\gamma \ge 1$)** | $h^\gamma$ | $\gamma h^{\gamma - 1}$ | $\gamma = 1 \Rightarrow$ Linear; $\gamma \to \infty \Rightarrow$ Furfine default-only |
| **Threshold / Furfine ($\tau \in (0, 1]$)** | $\mathbb{1}(h \ge \tau)$ | $0$ a.e. | $\tau = 1 \Rightarrow$ Default-only Furfine cascade |

#### Stopping Criterion, Edge Cases, and Complexity
- **Stopping Criterion:** Terminate at the first $t \le T_{\max}$ such that $\|h(t) - h(t-1)\|_\infty \le \varepsilon$ (default $\varepsilon = 10^{-12}$, $T_{\max} = 10{,}000$).
- **Edge Cases:** Zero shock $\psi = \mathbf{0} \implies h^* = \mathbf{0}, R = 0$; zero/negative initial equity $E_i \le 0 \implies h_i(0) = 1$ and $\Lambda_{i,\cdot} = \mathbf{0}$; isolated nodes have $h_i^* = h_i(0)$.
- **Complexity:** $O(T_{\text{iter}} N^2)$ per shock vector. Computing the full $N$-bank individual DebtRank profile $\{R(e_j)\}_{j=1}^N$ (stressing each bank $j$ by $\psi_j \in (0, 1]$ independently) requires $O(N \cdot T_{\text{iter}} N^2 / P)$ wall-clock time across $P$ cores via `std::thread::scope`.

---

## 4. Interbank Clearing with Bankruptcy Default Costs (Rogers & Veraart 2013, MS)

### 4.1 Model Primitives and Discontinuous Monotone Clearing Operator

From claims matrix $X$, define the bilateral nominal liabilities matrix $L = X^\top$ ($L_{ij} = X_{ji} \ge 0$, $L_{ii} = 0$), total nominal interbank obligations $\bar{p}_i = \sum_{j=1}^N L_{ij} = l_i \ge 0$, and the row-substochastic **relative liabilities matrix** $\Pi \in [0, 1]^{N \times N}$:

$$\Pi_{ij} = \begin{cases} \dfrac{L_{ij}}{\bar{p}_i} & \text{if } \bar{p}_i > 0, \\[6pt] 0 & \text{if } \bar{p}_i = 0. \end{cases}$$

Let $e \in \mathbb{R}_{\ge 0}^N$ denote each bank's external (operating/non-interbank) assets. (Senior external liabilities $e_i^L$ can be embedded either via net external cash flow $e_i = \max(0, e_i^A - e_i^L)$ when external debt is strictly senior, or via an auxiliary $(N+1)$-th non-bank sink node receiving pari-passu obligations $L_{i, N+1} = e_i^L$.)

Let $(\alpha, \beta) \in [0, 1]^2$ denote the Rogers & Veraart (2013) **bankruptcy recovery fractions**:
- $1 - \alpha \in [0, 1]$: proportional liquidation / fire-sale cost incurred on external assets $e_i$ upon default.
- $1 - \beta \in [0, 1]$: proportional bankruptcy / legal / administrative cost incurred on interbank receivables $(\Pi^\top p)_i$ upon default.
- Setting $\alpha = \beta = 1$ recovers the frictionless Eisenberg & Noe (2001) clearing model identically.

**Definition 4.1 (Rogers & Veraart 2013, Def. 2.1 — Clearing Operator $\Phi$).**
A payment vector $p \in [0, \bar{p}]$ is a **clearing payment vector** if it is a fixed point of $\Phi: [0, \bar{p}] \to [0, \bar{p}]$, defined componentwise by:

$$\Phi_i(p) = \begin{cases} \bar{p}_i & \text{if } e_i + \displaystyle\sum_{j=1}^N \Pi_{ji}\, p_j \ge \bar{p}_i, \\[10pt] \alpha\, e_i + \beta \displaystyle\sum_{j=1}^N \Pi_{ji}\, p_j & \text{if } e_i + \displaystyle\sum_{j=1}^N \Pi_{ji}\, p_j < \bar{p}_i. \end{cases}$$

Note that if $e_i + (\Pi^\top p)_i < \bar{p}_i$, then $\alpha e_i + \beta (\Pi^\top p)_i \le e_i + (\Pi^\top p)_i < \bar{p}_i$, so $\Phi$ maps $[0, \bar{p}]$ into $[0, \bar{p}]$.

**Theorem 4.1 (Existence & Lattice Structure — Rogers & Veraart 2013, Theorem 3.1).**
Even though $\Phi$ has downward jump discontinuities at the solvency boundary $e_i + (\Pi^\top p)_i = \bar{p}_i$ whenever $\alpha < 1$ or $\beta < 1$, $\Phi$ is **order-preserving** ($p \le q \implies \Phi(p) \le \Phi(q)$) on the complete lattice $([0, \bar{p}], \le)$. By the Knaster–Tarski Fixed Point Theorem, the set of clearing vectors $\mathcal{C} = \{p \in [0, \bar{p}] : \Phi(p) = p\}$ is a nonempty complete lattice possessing a unique **greatest clearing payment vector** $p^+$ and a unique **least clearing payment vector** $p^-$ such that $0 \le p^- \le p \le p^+ \le \bar{p}$ for all $p \in \mathcal{C}$.

**Eisenberg–Noe (2001) Linear Program ($\alpha = \beta = 1$).** When $\alpha = \beta = 1$, $\Phi(p) = \min(\bar{p}, e + \Pi^\top p)$ is continuous and concave, and $p^+$ solves the linear program:

$$\max_{p \in \mathbb{R}^N} \; \sum_{i=1}^N p_i \qquad \text{subject to} \quad \mathbf{0} \le p \le \bar{p}, \quad (I_N - \Pi^\top)\, p \le e.$$

---

### 4.2 Greatest Clearing Vector $p^+$: Modified Fictitious Default Algorithm

Following Rogers & Veraart (2013, Algorithm 1 & Theorem 3.6), $p^+$ is computed **exactly** in at most $N$ waves:

1. **Initialize:** $p^{(0)} = \bar{p}$, default set $\mathcal{D}^{(0)} = \emptyset$, wave index $k = 0$.
2. **Default Identification (Wave $k + 1$):**
   $$\mathcal{D}^{(k+1)} = \left\{ i \in \mathcal{N} : \bar{p}_i > 0 \;\text{ and }\; e_i + (\Pi^\top p^{(k)})_i < \bar{p}_i - \varepsilon_{\text{solv}} \right\}$$
   (with $\varepsilon_{\text{solv}} = 0$ mathematically, and an optional scale-invariant IEEE-754 tie tolerance $\varepsilon_{\text{solv}} = 10^{-14} \bar{p}_i$ to prevent spurious false defaults at exact zero-equity ties).
   By monotonicity of $\Phi$, $\mathcal{D}^{(k)} \subseteq \mathcal{D}^{(k+1)}$.
3. **Termination Check:** If $\mathcal{D}^{(k+1)} = \mathcal{D}^{(k)}$, **terminate**: $p^+ = p^{(k)}$ is the exact greatest clearing vector.
4. **Exact Linear Block Solve on $\mathcal{D} = \mathcal{D}^{(k+1)}$:** Partition $\mathcal{N} = \mathcal{D} \cup \mathcal{S}$ ($\mathcal{S} = \mathcal{N} \setminus \mathcal{D}$). Solvent banks pay $p_{\mathcal{S}}^{(k+1)} = \bar{p}_{\mathcal{S}}$, while defaulting banks satisfy:
   $$\bigl(I_{|\mathcal{D}|} - \beta\, \Pi_{\mathcal{D}, \mathcal{D}}^\top\bigr)\, p_{\mathcal{D}}^{(k+1)} = \alpha\, e_{\mathcal{D}} + \beta\, \Pi_{\mathcal{S}, \mathcal{D}}^\top\, \bar{p}_{\mathcal{S}}.$$
   Solve this $|\mathcal{D}| \times |\mathcal{D}|$ system via LU factorization with scaled partial pivoting, set $k \leftarrow k + 1$, and repeat Step 2.

#### Nonsingularity and Edge-Case Proof
- **Strict M-Matrix Property ($\beta < 1$):** Every column $j$ of $\Pi_{\mathcal{D}, \mathcal{D}}^\top$ equals row $j$ of $\Pi_{\mathcal{D}, \mathcal{D}}$, whose entries are nonnegative and sum to $\sum_{i \in \mathcal{D}} \Pi_{ji} \le 1$. Thus $\|\beta \Pi_{\mathcal{D}, \mathcal{D}}^\top\|_1 \le \beta < 1$, implying $\rho(\beta \Pi_{\mathcal{D}, \mathcal{D}}^\top) \le \beta < 1$. Therefore $M = I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D}, \mathcal{D}}^\top$ is a **strictly column diagonally dominant nonsingular M-matrix** with $M^{-1} = \sum_{m=0}^\infty (\beta \Pi_{\mathcal{D}, \mathcal{D}}^\top)^m \ge 0$, guaranteeing a unique nonnegative solution $p_{\mathcal{D}}^{(k+1)} \ge 0$.
- **Boundary Case ($\beta = 1$):** If a closed strongly connected component $C \subseteq \mathcal{D}$ has $\sum_{j \in C} \Pi_{ij} = 1$ for all $i \in C$, $M$ can become singular. In `banknet-rs`, if LU detects a near-zero pivot ($|u_{kk}| < 10^{-14} \|M\|_\infty$), the solver falls back to monotone fixed-point iteration $p^{(m+1)} = \Phi(p^{(m)})$ starting from $p^{(k)}$ (which converges monotonically downward to the exact greatest fixed point of the block).
- **Zero-Liability Banks:** If $\bar{p}_i = 0$, bank $i$ has $p_i = 0$, never defaults ($e_i + (\Pi^\top p)_i \ge 0 = \bar{p}_i$), and contributes zero outgoing obligations.

#### Default Decomposition and Bankruptcy Deadweight Loss
- **Fundamental (First-Wave) Defaults:** $\mathcal{D}_{\text{fund}} = \mathcal{D}^{(1)}$ (banks insolvent even if every counterparty pays $\bar{p}_j$ in full).
- **Contagious Defaults:** $\mathcal{D}_{\text{cont}} = \mathcal{D}^{(K)} \setminus \mathcal{D}^{(1)}$.
- **Shortfall:** $s_i = \bar{p}_i - p_i^+ \ge 0$, total interbank shortfall $S_{\text{tot}} = \sum_{i=1}^N (\bar{p}_i - p_i^+)$.
- **Direct Deadweight Bankruptcy Costs:**
  $$C_{\text{ext}} = (1 - \alpha) \sum_{i \in \mathcal{D}} e_i, \qquad C_{\text{ib}} = (1 - \beta) \sum_{i \in \mathcal{D}} (\Pi^\top p^+)_i, \qquad C_{\text{total}} = C_{\text{ext}} + C_{\text{ib}}.$$
- **Post-Clearing Equity:** $E_i^{\text{post}} = \max\!\bigl(0,\; e_i + (\Pi^\top p^+)_i - \bar{p}_i\bigr)$.

---

### 4.3 Least Clearing Vector $p^-$ and Equilibrium Multiplicity Gap

When $\alpha < 1$ or $\beta < 1$, self-fulfilling runs can trap the network at a strictly inferior clearing equilibrium $p^- < p^+$. `banknet-rs` computes $p^-$ via monotone upward Tarski iteration accelerated by exact block solves:
1. Initialize $q^{(0)} = \mathbf{0}$.
2. Iterate $q^{(m+1)} = \Phi(q^{(m)})$ until the solvent set $\mathcal{S}(q^{(m)})$ stabilizes; at each stabilized set $\mathcal{D} = \mathcal{N} \setminus \mathcal{S}$, solve $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D}, \mathcal{D}}^\top) q_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S}, \mathcal{D}}^\top \bar{p}_{\mathcal{S}}$ (handling $\beta = 1$ zero-equity closed cycles by keeping zero payment on unseeded closed cycles) and verify $\Phi(q) = q$ with $\|q - \Phi(q)\|_\infty \le \varepsilon$.
3. Report the **multiplicity gap** $\Delta_{\text{mult}} = \|p^+ - p^-\|_1$ and excess defaults $|\mathcal{D}(p^-)| - |\mathcal{D}(p^+)|$.

---

### 4.4 Rescue Consortia Feasibility (Rogers & Veraart 2013, Section 4)

Because defaults destroy $(1-\alpha)e_i + (1-\beta)(\Pi^\top p^+)_i$ of economic value, a consortium $M \subseteq \mathcal{S}(p^+)$ of solvent banks may strictly profit by injecting capital $\tau_i$ into a failing subset $B \subseteq \mathcal{D}(p^+)$ to avert default costs.

For a full-system rescue ($B = \mathcal{D}(p^+)$) restoring full payments $\bar{p}$, the minimum injection required for each bank $i \in \mathcal{D}(p^+)$ is:

$$\tau_i = \max\!\bigl(0,\; \bar{p}_i - e_i - (\Pi^\top \bar{p})_i\bigr), \qquad T_{\text{req}} = \sum_{i \in \mathcal{D}(p^+)} \tau_i.$$

The gross benefit accrued by consortium $M$ from avoiding counterparty shortfalls is:

$$G(M) = \sum_{j \in M} \Bigl[(\Pi^\top \bar{p})_j - (\Pi^\top p^+)_j\Bigr] = \sum_{j \in M} \sum_{i \in \mathcal{D}(p^+)} \Pi_{ij}\, (\bar{p}_i - p_i^+).$$

By Rogers & Veraart (2013, Proposition 4.1), a collective rescue by consortium $M$ is **collectively incentive-compatible** (net surplus strictly positive) if and only if:

$$\text{NetSurplus}(M) = G(M) - T_{\text{req}} > 0.$$

#### Complexity
- Exact Modified Fictitious Default Algorithm for $p^+$: $O\bigl(\sum_{k=1}^K |\mathcal{D}^{(k)}|^3\bigr)$ worst-case $O(N^4)$, and typically $O(N^2 + |\mathcal{D}|^3)$ when only a small fraction of banks default.

---

## 5. Leverage-Targeting Fire-Sale Cascades (Greenwood, Landier & Thesmar 2015, JFE)

### 5.1 Single-Round Analytical GLT Framework

Consider $N$ banks ($i = 1, \dots, N$) investing across $K$ illiquid asset classes ($k = 1, \dots, K$), plus optional risk-free cash with zero price impact:

- $A = \operatorname{diag}(A_1, \dots, A_N)$: initial total assets ($A_i > 0$).
- $E = (E_1, \dots, E_N)^\top$: initial equity ($E_i > 0$), $E_{\text{tot}} = \sum_{i=1}^N E_i$.
- $D_i = A_i - E_i \ge 0$: initial debt; $B = \operatorname{diag}(b_1, \dots, b_N)$ with **debt-to-equity leverage** $b_i = D_i / E_i = A_i / E_i - 1 \ge 0$.
- $M \in \mathbb{R}_{\ge 0}^{N \times K}$: portfolio weight matrix where $M_{ik} = X_{ik}^{\text{port}} / A_i$ satisfies $\sum_{k=1}^K M_{ik} \le 1$.
- $L_{\text{imp}} = \operatorname{diag}(\ell_1, \dots, \ell_K)$: diagonal matrix of linear price-impact slopes $\ell_k \ge 0$ (return drop per unit of dollar net sales; e.g., GLT 2015 baseline $\ell_k = 10^{-13}\,\text{USD}^{-1}$, corresponding to $10\,\text{bps}$ price drop per $\$10\,\text{B}$ liquidated).

#### Exact Leverage-Targeting Deleveraging Derivation

Given an exogenous round-1 asset return shock $f_1 \in \mathbb{R}^K$ ($f_{1,k} < 0$ represents a price drop):

1. **Direct Return & Equity Impact:** Bank $i$'s portfolio return is $r_{1,i} = (M f_1)_i$, causing mark-to-market equity change $\Delta E_{1,i} = A_i r_{1,i}$, post-shock equity $E_i' = E_i + A_i r_{1,i}$, and unchanged debt $D_i$.
2. **Exact Asset Liquidation to Restore Leverage $b_i = D_i / E_i$:** Let $\phi_{1,i}$ denote bank $i$'s dollar **net asset purchases** ($\phi_{1,i} < 0$ means asset sales) funded by debt change $\Delta D_i = \phi_{1,i}$:
   $$\frac{D_i + \phi_{1,i}}{E_i + A_i r_{1,i}} = b_i = \frac{D_i}{E_i} \iff \phi_{1,i} = b_i A_i r_{1,i} = b_i A_i (M f_1)_i.$$
   Equivalently in matrix notation (GLT 2015, Eq. 2 & Eq. 5):
   $$\phi_1 = A B M f_1 \in \mathbb{R}^N.$$
   Notice that an all-equity bank ($b_i = 0$) conducts zero fire sales ($\phi_{1,i} = 0$).
3. **Proportional Liquidation across Asset Classes:** Under proportional rebalancing, aggregate dollar net purchases per asset class are:
   $$\Phi_1 = M^\top \phi_1 = M^\top A B M f_1 \in \mathbb{R}^K.$$
4. **Second-Round Fire-Sale Price Impact:**
   $$f_2 = L_{\text{imp}}\, \Phi_1 = L_{\text{imp}} M^\top A B M f_1 \in \mathbb{R}^K.$$
5. **Second-Round Equity Spillover Losses:**
   $$\Delta E_2 = A M f_2 = A M L_{\text{imp}} M^\top A B M f_1 \in \mathbb{R}^N.$$

#### Exact GLT Systemic Vulnerability Decomposition (GLT 2015, Eqs. 7–10)

- **Aggregate Vulnerability ($AV$)** — fraction of aggregate banking-sector equity wiped out by fire-sale spillovers:
  $$AV(f_1) = -\frac{\mathbf{1}_N^\top \Delta E_2}{E_{\text{tot}}} = -\frac{\mathbf{1}_N^\top A M L_{\text{imp}} M^\top A B M f_1}{\sum_{i=1}^N E_i}.$$
- **Bank $i$'s Indirect Vulnerability ($IV_i$)** — fraction of bank $i$'s own equity lost to system-wide fire sales:
  $$IV_i(f_1) = -\frac{\Delta E_{2,i}}{E_i} = -(1 + b_i)\, \bigl(M L_{\text{imp}} M^\top A B M f_1\bigr)_i.$$
- **Bank $i$'s Systemicness ($S_i$)** — fraction of aggregate banking-sector equity wiped out specifically by bank $i$'s own deleveraging:
  $$S_i(f_1) = -\frac{\mathbf{1}_N^\top A M L_{\text{imp}} M^\top A B\, e_i e_i^\top M f_1}{E_{\text{tot}}} = \frac{1}{E_{\text{tot}}} \cdot A_i \cdot b_i \cdot \bigl(-(M f_1)_i\bigr) \cdot \kappa_i,$$
  where $\kappa_i = \bigl(M L_{\text{imp}} M^\top A \mathbf{1}_N\bigr)_i = \sum_{j=1}^N A_j \sum_{k=1}^K M_{jk} \ell_k M_{ik}$ is bank $i$'s **portfolio connectedness** (system-wide dollar loss per dollar sold by bank $i$).
- **Exact Additivity Identity:**
  $$\sum_{i=1}^N S_i(f_1) = AV(f_1).$$
- **Gradient & Worst-Case Stress Shock Direction:**
  $$\nabla_{f_1} AV = -\frac{1}{E_{\text{tot}}} M^\top B A M L_{\text{imp}} M^\top A \mathbf{1}_N \in \mathbb{R}^K, \qquad f_1^* = \frac{\nabla_{f_1} AV}{\|\nabla_{f_1} AV\|_2} \cdot (-\|f_1\|_2).$$

---

### 5.2 Multi-Round Dynamic Fire-Sale Cascade

Extending GLT (2015) to $t = 0, 1, \dots, T_{\max}-1$ discrete rounds with exact balance-sheet tracking, insolvency capping, and price-floor constraints (Duarte & Eisenbach 2021):

Let $X_{ik}^{(0)} = A_i M_{ik}$ be bank $i$'s initial dollar holding of asset class $k$, $C_i^{(0)} = A_i \bigl(1 - \sum_{k=1}^K M_{ik}\bigr) \ge 0$ its riskless cash, $D_i^{(0)} = A_i - E_i$, $E_i^{(0)} = E_i$, target leverage $b_i^{\text{target}} = D_i^{(0)} / E_i^{(0)}$, and active set $\mathcal{A}^{(0)} = \{i : E_i^{(0)} > 0\}$. Given $f^{(0)} = f_1 \in [-1, \infty)^K$, at round $t$:

1. **Mark-to-Market Valuation:** For every active bank $i \in \mathcal{A}^{(t)}$:
   $$\Delta E_i^{(t)} = \sum_{k=1}^K X_{ik}^{(t)} f_k^{(t)}, \quad \tilde{X}_{ik}^{(t)} = X_{ik}^{(t)} \bigl(1 + f_k^{(t)}\bigr), \quad \tilde{E}_i^{(t)} = E_i^{(t)} + \Delta E_i^{(t)}, \quad \tilde{A}_i^{(t)} = C_i^{(t)} + \sum_{k=1}^K \tilde{X}_{ik}^{(t)}.$$
2. **Insolvency vs. Leverage-Targeting Liquidation:**
   - **Case A (Default, $\tilde{E}_i^{(t)} \le 0$):** Bank $i$ defaults, liquidates fraction $\lambda_{\text{def}} \in [0, 1]$ (default $\lambda_{\text{def}} = 1.0$) of its remaining illiquid assets, $\phi_{ik}^{(t)} = -\lambda_{\text{def}} \tilde{X}_{ik}^{(t)}$, sets $E_i^{(t+1)} = 0$, $X_{ik}^{(t+1)} = 0$, and leaves $\mathcal{A}^{(t+1)}$.
   - **Case B (Solvent, $\tilde{E}_i^{(t)} > 0$):** Let $I_i^{(t)} = \sum_{k=1}^K \tilde{X}_{ik}^{(t)}$ be bank $i$'s remaining illiquid holdings. Under **asymmetric deleveraging** (default: banks only sell when leverage exceeds target, $D_i^{(t)} > b_i^{\text{target}} \tilde{E}_i^{(t)}$), desired dollar sales are:
     $$s_i^{(t)} = \min\!\left(I_i^{(t)},\; \max\!\bigl(0,\; D_i^{(t)} - b_i^{\text{target}} \tilde{E}_i^{(t)}\bigr)\right).$$
     (In **symmetric** mode, negative $s_i^{(t)}$ permits proportional buying on positive shocks.)
     - **Proportional Liquidation Rule** (`LiquidationRule::Proportional`):
       $$\phi_{ik}^{(t)} = -s_i^{(t)}\, \frac{\tilde{X}_{ik}^{(t)}}{I_i^{(t)}} \qquad (I_i^{(t)} > 0).$$
     - **Liquidity Pecking-Order Rule** (`LiquidationRule::LiquidityPeckingOrder`, GLT 2015 Section 2.2): sort asset classes in ascending order of price impact $\ell_{\pi(1)} \le \ell_{\pi(2)} \le \dots \le \ell_{\pi(K)}$ and liquidate the most liquid asset classes first until cumulative sales reach $s_i^{(t)}$.
     - Update surviving bank balance sheet:
       $$X_{ik}^{(t+1)} = \tilde{X}_{ik}^{(t)} + \phi_{ik}^{(t)}, \quad D_i^{(t+1)} = D_i^{(t)} - s_i^{(t)}, \quad E_i^{(t+1)} = \tilde{E}_i^{(t)}, \quad C_i^{(t+1)} = C_i^{(t)}.$$
3. **Price Impact Transition:** Aggregate dollar net flow per asset class $\Phi_k^{(t)} = \sum_{i=1}^N \phi_{ik}^{(t)}$ drives next-round returns:
   - **Linear Price Impact** (`PriceImpactModel::Linear`): $f_k^{(t+1)} = \max\!\bigl(-1,\; \ell_k \Phi_k^{(t)}\bigr)$.
   - **Exponential (Log-Linear) Price Impact** (`PriceImpactModel::Exponential`): $f_k^{(t+1)} = \exp\!\bigl(\ell_k \Phi_k^{(t)}\bigr) - 1 \in (-1, \infty)$ (automatically guarantees prices stay strictly positive).
4. **Termination & Amplification Stability:**
   Stop when $\|f^{(t+1)}\|_\infty \le \varepsilon$ (default $\varepsilon = 10^{-12}$) or $t + 1 = T_{\max}$. In the unconstrained linear regime, defining the $K \times K$ **fire-sale amplification matrix**
   $$\mathcal{G} = L_{\text{imp}} M^\top A B M,$$
   multi-round prices follow $f^{(t)} = \mathcal{G}^t f^{(0)}$, converging geometrically iff $\rho(\mathcal{G}) < 1$ with cumulative price decline $f_{\text{cum}} = (I_K - \mathcal{G})^{-1} f^{(0)}$ and **spillover amplification ratio** $\mu = \bigl(\sum_{t \ge 1} \sum_i (-\Delta E_i^{(t)})\bigr) / \bigl(\sum_i (-\Delta E_i^{(0)})\bigr)$.

---

### 5.3 Multi-Scenario Monte Carlo Engine ($S \ge 1{,}000$), Exact DOF Adjustments & Bootstrap Inference

To quantify tail fire-sale risk across $S$ shock scenarios (benchmark $S = 1{,}000$, $N = 500$ banks):

1. **Correlated Factor Shock Generator:**
   Given mean shock vector $\mu_f \in \mathbb{R}^K$ and symmetric positive definite covariance matrix $\Sigma_f \in \mathbb{R}^{K \times K}$, compute the lower-triangular Cholesky factor $\Sigma_f = C C^\top$ ($C_{jj} > 0$). For scenario $s \in \{0, \dots, S - 1\}$, seed an independent `Xoshiro256PlusPlus` stream via `SplitMix64(master_seed ^ s)` and draw $z^{(s)} \sim \mathcal{N}(0, I_K)$:
   - **Multivariate Normal:** $f^{(s)} = \mu_f + C z^{(s)}$.
   - **Multivariate Student-$t_\nu$** ($\nu > 2$ degrees of freedom for fat-tailed crisis regimes): draw $u^{(s)} \sim \chi^2_\nu$ via Marsaglia–Tsang Gamma($\nu/2, 2$) and set
     $$f^{(s)} = \mu_f + \sqrt{\frac{\nu - 2}{\nu}}\, \frac{C z^{(s)}}{\sqrt{u^{(s)} / \nu}}$$
     (normalized so $\operatorname{Cov}(f^{(s)}) = \Sigma_f$ identically when $\nu > 2$; raw unscaled $t_\nu$ option also documented).
   - **Deterministic Multi-Core Parallelism:** Partition scenario indices $0 \dots S-1$ across $P = \text{available\_parallelism}()$ threads using `std::thread::scope`. Because each scenario $s$ derives its RNG state purely from `(master_seed, s)`, results are bit-for-bit invariant to thread count $P$.
2. **Exact Sample Moments and Small-Sample Degrees-of-Freedom Corrections:**
   Let $y_1, \dots, y_S$ be any scalar scenario metric (e.g., Aggregate Vulnerability $AV^{(s)}$, total equity loss, default count). Using Welford's one-pass numerically stable recurrence:
   - Sample mean: $\bar{y} = \frac{1}{S} \sum_{s=1}^S y_s$.
   - Unbiased sample variance (Bessel $S - 1$ DOF correction, $S \ge 2$):
     $$s_y^2 = \frac{1}{S - 1} \sum_{s=1}^S (y_s - \bar{y})^2, \qquad s_y = \sqrt{s_y^2}.$$
   - Adjusted Fisher–Pearson sample skewness ($S \ge 3$):
     $$G_1 = \frac{\sqrt{S(S - 1)}}{S - 2} \cdot \frac{\frac{1}{S}\sum_{s=1}^S (y_s - \bar{y})^3}{\left(\frac{1}{S}\sum_{s=1}^S (y_s - \bar{y})^2\right)^{3/2}}.$$
   - Unbiased sample excess kurtosis ($S \ge 4$):
     $$G_2 = \frac{S - 1}{(S - 2)(S - 3)} \left[ (S + 1) \left( \frac{\frac{1}{S}\sum_{s=1}^S (y_s - \bar{y})^4}{\left(\frac{1}{S}\sum_{s=1}^S (y_s - \bar{y})^2\right)^2} - 3 \right) + 6 \right].$$
3. **Exact Tail Risk Measures ($\text{VaR}_\alpha$ and Expected Shortfall $\text{ES}_\alpha$):**
   Sort scenario losses $y_{(1)} \le y_{(2)} \le \dots \le y_{(S)}$. For confidence level $\alpha \in (0, 1)$ (e.g., $0.90, 0.95, 0.99$):
   - **Value-at-Risk ($\text{VaR}_\alpha$)** using Hyndman & Fan (1996) Type 7 continuous quantile (matching NumPy/R default): let $h = 1 + (S - 1)\alpha$, $j = \lfloor h \rfloor$, $\gamma = h - j$, then $\widehat{\text{VaR}}_\alpha = (1 - \gamma) y_{(j)} + \gamma y_{(\min(j+1, S))}$.
   - **Expected Shortfall ($\text{ES}_\alpha$ / CVaR):** exact tail conditional mean over the upper $(1 - \alpha)$ fraction (Acerbi & Tasche 2002):
     $$\widehat{\text{ES}}_\alpha = \frac{1}{S - S\alpha} \left[ \sum_{r = \lfloor S\alpha \rfloor + 2}^{S} y_{(r)} + \bigl(\lfloor S\alpha \rfloor + 1 - S\alpha\bigr)\, y_{(\lfloor S\alpha \rfloor + 1)} \right]$$
     (exact coherent continuous estimator using $S - S\alpha$ as the exact algebraic sum of numerator weights so constant vectors satisfy $\widehat{\text{ES}}_\alpha([c; S]) = c$ to 0 ULPs, reducing to the simple average of the top $k = S(1 - \alpha)$ observations whenever $S(1-\alpha)$ is an integer, e.g., top $50$ scenarios for $S=1{,}000, \alpha=0.95$).
4. **Nonparametric Bootstrap Uncertainty Quantification ($B$ Resamples):**
   Drawing $B$ bootstrap resamples (with replacement, deterministic `Xoshiro256PlusPlus` seed) of size $S$ from $\{y_1, \dots, y_S\}$, compute $\hat{\theta}^{*(b)}$ for $\theta \in \{\mathbb{E}[AV], \text{VaR}_{95}, \text{ES}_{95}\}$:
   - Bootstrap standard error with $B - 1$ DOF: $\widehat{\text{SE}}_{\text{boot}}(\hat{\theta}) = \sqrt{\frac{1}{B-1} \sum_{b=1}^B (\hat{\theta}^{*(b)} - \bar{\theta}^*)^2}$.
   - Percentile 95% confidence interval: $[\hat{\theta}^*_{(0.025)}, \hat{\theta}^*_{(0.975)}]$ via Type 7 quantiles.

#### Complexity
- Total work across $S$ scenarios: $O(S \cdot T_{\max} \cdot N K)$ plus $O(S \log S + B S \log S)$ for quantile/bootstrap aggregation.
- Wall-clock time across $P$ threads: $O(S T_{\max} N K / P)$.

---

## 6. Numerical Stability and Parity Verification Standards

1. **Compensated Summation:** All inner products, matrix row/column marginal sums, and equity loss aggregations use Kahan–Babuška–Neumaier compensated summation (`neumaier_sum`), reducing rounding error from $O(N \varepsilon_{\text{mach}})$ to $O(\varepsilon_{\text{mach}})$.
2. **Log-Sum-Exp:** Log-domain RAS and Gibbs/Boltzmann sampling evaluate $\operatorname{lse}(z) = m + \ln\sum \exp(z_i - m)$ to eliminate IEEE-754 underflow/overflow across extreme bank-size ratios ($> 10^6\times$).
3. **Linear Algebra Pivoting:** Dense linear solves in Rogers–Veraart clearing and Leontief DebtRank use LU factorization with **scaled partial pivoting** (row-equilibrated pivot choice $\arg\max_{r \ge k} |A_{rk}| / s_r$ where $s_r = \max_c |A_{rc}|$).
4. **Input Sanitization:** Every public API rejects `NaN`, `±Inf`, negative marginals, dimension mismatches, and infeasible parameters cleanly with typed `BanknetError` variants; library code contains **zero** `.unwrap()` or `.expect()` calls.
5. **Parity Target ($10^{-10}$):**
   - RAS matrix: $\max_{i,j} |X_{ij}^{\text{rust}} - X_{ij}^{\text{ref}}| \le 10^{-10}$ and marginal residuals $\le 10^{-12}$.
   - MinDens deterministic greedy matrix: exact marginal residuals $\le 10^{-12}$, zero diagonal, link count $\le 2N - 1$, identical tie-broken selection parity $\le 10^{-10}$.
   - DebtRank (Battiston 2012, Bardoscia 2015 linear & $\alpha$-nonlinear): $\max_i |h_i^{*,\text{rust}} - h_i^{*,\text{ref}}| \le 10^{-10}$ and $|R^{\text{rust}} - R^{\text{ref}}| \le 10^{-10}$.
   - Rogers–Veraart clearing ($p^+, p^-$ across $(\alpha, \beta) \in [0, 1]^2$): $\max_i |p_i^{\text{rust}} - p_i^{\text{ref}}| \le 10^{-10}$.
   - Greenwood–Landier–Thesmar fire-sale losses ($AV, IV_i, S_i$, multi-round trajectories): $\le 10^{-10}$ against independent Python/NumPy/SciPy reference implementations on both $N = 50$ parity networks and empirical FDIC/BIS networks.

---

## 7. Academic References

1. **Acerbi, C., & Tasche, D. (2002).** On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503.
2. **Anand, K., Craig, B., & von Peter, G. (2015).** Filling in the blanks: Network structure and interbank clearing. *Journal of Banking & Finance*, 51, 49–60.
3. **Bacharach, M. (1965).** Estimating nonnegative matrices from marginal data. *International Economic Review*, 6(3), 294–310.
4. **Bardoscia, M., Battiston, S., Caccioli, F., & Caldarelli, G. (2015).** DebtRank: A microscopic foundation for shock propagation. *PLoS ONE*, 10(6), e0130406.
5. **Bardoscia, M., Caccioli, F., Perotti, J. I., Vivaldo, G., & Caldarelli, G. (2016).** Distress propagation in complex networks: The case of non-linear DebtRank. *PLoS ONE*, 11(10), e0163825.
6. **Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012).** DebtRank: Too central to fail? Financial networks, the FED and systemic risk. *Scientific Reports*, 2, 541.
7. **Brualdi, R. A. (1968).** Convex sets of non-negative matrices. *Canadian Journal of Mathematics*, 20, 144–157.
8. **Duarte, F., & Eisenbach, T. M. (2021).** Fire-sale spillovers and systemic risk. *Journal of Finance*, 76(3), 1251–1294.
9. **Eisenberg, L., & Noe, T. H. (2001).** Systemic risk in financial systems. *Management Science*, 47(2), 236–249.
10. **Greenwood, R., Landier, A., & Thesmar, D. (2015).** Vulnerable banks. *Journal of Financial Economics*, 115(3), 471–485.
11. **Hyndman, R. J., & Fan, Y. (1996).** Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
12. **Rogers, L. C. G., & Veraart, L. A. M. (2013).** Failure and rescue in an interbank network. *Management Science*, 59(4), 882–898.
13. **Sinkhorn, R. (1967).** Diagonal equivalence to matrices with prescribed row and column sums. *The American Mathematical Monthly*, 74(4), 402–405.
14. **Upper, C., & Worms, A. (2004).** Estimating bilateral exposures in the German interbank market: Is there a danger of contagion? *European Economic Review*, 48(4), 827–849.
