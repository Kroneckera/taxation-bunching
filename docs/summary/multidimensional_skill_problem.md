# Multidimensional Skill Taxation Problem

This note extracts the continuous planner problem from `multidimensional_skill_010522.tex` and records the required ingredients for reproducing or extending the analysis. Section 6 (Quantitative Analysis) provides the implementation details relied on below.

## Section 6 checklist
- No disability insurance program enters the quantitative block: the section only infers the joint skill distribution using ACS earnings and O*NET task intensities plus calibration targets.
- The assignment measure \(\gamma\) is the planner’s joint distribution over (worker input, coworker input, firm project). It enforces self-matching for each task and positive sorting with firm productivity, i.e. \(\gamma\in\Gamma(F_x,F_x,F_z)\).


## Utility choices and resource mappings
- **Direct utility definition**: For a worker with consumption \(c\) and effort vector \(\ell=(\ell_c,\ell_m)\), the period utility is
   \[
   U(c,\ell)=u(c)-\kappa(\ell_c^\rho+\ell_m^\rho), \quad \rho>2,\ \kappa>0.
   \]
   Effort enters only through task-specific components; the tasks implemented in the planner satisfy \(x_s=\alpha_s\ell_s\).
- **Consumption utility**: Baseline calibration sets \(u(c)=c\). When needed, we can instead adopt CRRA or log forms:
   - Power utility \(u(c)=\frac{c^{1-\sigma}-1}{1-\sigma}\) for \(\sigma\neq 1\).
   - Log utility \(u(c)=\log c\) as the \(\sigma\to 1\) limit.
   The indirect quantity stored in the planner problem is \(\tilde{c}(p)=u(c(\alpha))\) regardless of the chosen form (we keep a tilde to distinguish stored utility from raw consumption).
- **Labor disutility mapping**: Recall \(x_s=\alpha_s\ell_s\) and we set \(\tilde{x}_s(p)=x_s(\alpha)^\rho\). The resource cost of delivering disutility is
   \[
   \mathcal{X}_s(\tilde{x}_s)= -\tfrac12 \tilde{x}_s^{2/\rho} = -\tfrac12 x_s(\alpha)^2,
   \]
   so \(\mathcal{X}'_s(\tilde{x}_s) = -\tfrac1\rho \tilde{x}_s^{2/\rho-1}\). This definition does not change with the choice of \(u(c)\).
   Section 6 sets the effort curvature at \(\rho = 2.8\), so \(\zeta = 2/\rho \approx 0.714\). Keep this pair \((\rho,\zeta)=(2.8, 2/2.8)\) for every benchmark/uniform/empirical run unless a robustness check explicitly varies the curvature.

## Given Elements
- **Worker types**: Each worker has cognitive and manual skills \(\alpha=(\alpha_c,\alpha_m)\) drawn from distribution \(\Phi\) with density \(\phi\).
- **Preferences**: Utility \(U(c,\ell)=u(c)-\kappa(\ell_c^\rho+\ell_m^\rho)\) with \(\rho>2,\kappa>0\); labor inputs satisfy \(x_s=\alpha_s\ell_s\) for task \(s\in\{c,m\}\).
- **Technology and assignment**: Firms of type \(z\in Z\) organize two-worker teams with output \(y(x_1,x_2,z)=z(x_{1c}x_{2c}+x_{1m}x_{2m})\). Optimal assignment self-matches workers within tasks and positively sorts team quality \(X=x_c^2+x_m^2\) with firm productivity \(z\); \(\gamma\) implements this matching.
- **Outside option**: Each worker must receive utility at least \(\underline{\mathcal U}\).
- **Promise-keeping target**: Social welfare must exceed \(\mathcal U\).

## Needed Outputs
- **Allocations** \(\{c(\alpha),x_c(\alpha),x_m(\alpha)\}\) for every type that satisfy incentive, participation, and resource feasibility.
- **Assignment measure** \(\gamma \in \Gamma(F_x,F_x,F_z)\) respecting marginal distributions and delivering optimal sorting.
- **Characterization of bunching**: Identify regions where allocations coincide across types and describe whether they are blunt or targeted.

## Modeling simplifications (kept explicit)
1. **Preference separability**: Disutility from effort is additively separable across tasks with a common \(\rho\) and \(\kappa\); no cross-task complementarity enters utility.
2. **Bilinear production**: Team output takes the form \(z(x_{1c}x_{2c}+x_{1m}x_{2m})\), which (combined with supermodularity) implies self-matching and positive sorting.
3. **Effective-skill index**: Self-matching collapses the planner’s problem to the effective skill index \(X=x_c^2+x_m^2\), allowing the Legendre-transform linearization used later.
4. **Convexity-based IC handling**: Incentive constraints are enforced by requiring the indirect utility to be convex in transformed types \(p\), enabling the linearized problem described below.

## Continuous Planner Problem
Minimize the resource cost of achieving promised welfare (resource costs defined via \(\mathcal{C}\) and \(\mathcal{X}\) below):
\[
\min_{(c,x),\gamma} \int \left(c(\alpha) - \tfrac12 z(\alpha) (x_c^2(\alpha)+x_m^2(\alpha))\right) d\Phi(\alpha)
\]
subject to:
1. **Incentive compatibility** (all \(\alpha,\hat\alpha\)):
   \[
   U\left(c(\alpha), \tfrac{x_c(\alpha)}{\alpha_c}, \tfrac{x_m(\alpha)}{\alpha_m}\right) \ge U\left(c(\hat\alpha), \tfrac{x_c(\hat\alpha)}{\alpha_c}, \tfrac{x_m(\hat\alpha)}{\alpha_m}\right).
   \]
2. **Participation**: \(U(c(\alpha),x_c(\alpha)/\alpha_c,x_m(\alpha)/\alpha_m) \ge \underline{\mathcal U}\).
3. **Promise keeping**: \(\int U(\cdot) d\Phi \ge \mathcal U\).
4. **Feasible assignment**: \(\gamma\) self-matches workers and sorts \(X\) with \(z\) (captured by \(\gamma \in \Gamma\)).

A convenient reparameterization uses skill inverses \(p_s=\kappa\alpha_s^{-\rho}\), stored consumption utilities \(\tilde{c}(p)=u(c(\alpha))\), and labor disutilities \(\tilde{x}_s(p)=x_s(\alpha)^\rho\). Using \(\mathcal{C}(\tilde{c}(p)) = u^{-1}(\tilde{c}(p))\) and \(\mathcal{X}_s(\tilde{x}_s) = -\tfrac12 \tilde{x}_s^{2/\rho}\) (so \(\mathcal{X}_s\) depends on the original task level \(x_s(\alpha)\)), the problem becomes:
\[
\min_{(\tilde{c},\tilde{x})\in\mathcal I} \int \left(\mathcal C(\tilde{c}(p)) + z(p)(\mathcal X_c(\tilde{x}_c(p))+\mathcal X_m(\tilde{x}_m(p)))\right) \pi(p) dp
\]
with linear constraints:
\[
\begin{aligned}
&\tilde{c}(p) - p_c \tilde{x}_c(p) - p_m \tilde{x}_m(p) \ge \tilde{c}(q) - p_c \tilde{x}_c(q) - p_m \tilde{x}_m(q),\\
&\tilde{c}(p) - p_c \tilde{x}_c(p) - p_m \tilde{x}_m(p) \ge \underline{\mathcal U},\\
&\int (\tilde{c}(p) - p_c \tilde{x}_c(p) - p_m \tilde{x}_m(p)) \pi(p) dp \ge \mathcal U.
\end{aligned}
\]
Here \(x_s(\alpha)\) denotes effective task allocations in the original coordinates, \(\tilde{x}_s(p)\) denotes the reparameterized disutility arguments, \(\mathcal{C}\) is the inverse of \(u\), and \(\mathcal{X}_s\) converts disutility back into quadratic task costs.

## Experiments section

### Benchmark without IC constraints
- **Setup/problem**: Start from the original planner objective
   \[
   \min_{c,x} \int \left(c(\alpha) - \tfrac12 z(\alpha)(x_c^2(\alpha)+x_m^2(\alpha))\right) d\Phi(\alpha)
   \]
  but drop incentive constraints, outside-option constraints, and set \(z(\alpha)=1\). **Do keep promise keeping**: introduce a Lagrange multiplier \(\lambda\) on \(\int U(\cdot)d\Phi \ge \mathcal U\). For \(u(c)=c\) the Lagrangian reads
  \[
  \mathcal L = \int \Big[c(\alpha) - \tfrac12(x_c^2+x_m^2) + \lambda\big(c(\alpha) - \kappa(x_c/\alpha_c)^{\rho} - \kappa(x_m/\alpha_m)^{\rho}\big)\Big] d\Phi - \lambda \mathcal U.
  \]
  The same step applies for other \(u(c)\) by replacing the linear term in \(c\) with \(u(c)\).
- **Solution**: FOCs give \(c(\alpha)=\mathcal{U}+\kappa(x_c/\alpha_c)^{\rho}+\kappa(x_m/\alpha_m)^{\rho}\) when \(\lambda=1\); in general \(c(\alpha)=(1+\lambda)^{-1}\big(\lambda\kappa[(x_c/\alpha_c)^{\rho}+(x_m/\alpha_m)^{\rho}] + \text{const}\big)\) with \(\lambda\) pinned by the promise constraint. Effort FOCs still imply \(x_s(\alpha) \propto \alpha_s^{\rho/(\rho-2)}\). Because effort costs are separable, each task is solved independently and there is a one-to-one mapping between \(x_s\) and \(\alpha_s\); this eliminates bunching entirely.
- **Implications**: This explicit solution is the analytic yardstick reported in Section 7; it highlights the distortions introduced purely by ICs when moving to the uniform or empirical experiments.
- **Execution/test**: No numerical solver is needed—compute \(x_s(\alpha)\) from the closed-form rule and confirm it reproduces the “benchmark” figures in the paper (e.g., log–log slope \(\rho/(\rho-2)\), zero wedges at the top).

### Uniform baseline
- **Bounds**: price grids obey \(p_c, p_m \in [0.5, 1.0]\); the solver evenly spaces grid points within that interval but we keep the bounds fixed.
- **Productivity**: deterministic \(z=1\) for every team, so there is no distribution over firm projects.
- **Utility targets**: planner uses \(u(c)=c\), imposes \(\underline{\mathcal U}=0\), and sets the promise level \(\mathcal U\) equal to the welfare produced by the baseline allocation (default in the tutorial scripts). Consumption is restricted to \(c\ge 0\).
- **Execution/test**: in any solver implementation, run the uniform baseline, confirm the log shows the stated bounds, `sum(Pi)=1`, and that convergence occurs with the degenerate \(z\) specification.

### Real-data (empirical \(\Pi\) and \(F_z\))
- **Bounds**: read directly from the NPZ produced by `generate_tutorial_data.py`; `pc`, `pm`, and `z_vals` inherit their supports from the KDE step, so no explicit numeric bounds are hardcoded.
- **Productivity**: use the empirical `z_vals`/`z_dist` pair—this is the "real" distribution, not a uniform proxy, so the solver must treat \(z\) as stochastic.
- **Utility targets**: same primitives as above (\(u(c)=c\), \(\underline{\mathcal U}=0\)). The promised welfare \(\mathcal U\) matches whatever target is implied by the empirical allocation in the NPZ file, hence no manual restatement of the grid size or welfare is required.
- **Execution/test**: run `example_data_distribution(path_to_npz)`; verify that `Pi` and `z_dist` integrate to one, that the log prints the empirical support, and that the planner solves without modifying bounds. This is the configuration used for the "real data" column in the paper's experiments.

## Tax Wedge Formula

The optimal marginal tax wedge captures the difference between the worker's marginal rate of substitution (MRS) between task \(x_s\) and consumption \(c\), and the corresponding marginal rate of transformation (MRT).

### General Definition
\[
1 - \tau_s := \frac{v'\big( \frac{x_s(\alpha)}{\alpha_s} \big) \frac{1}{\alpha_s}}{u'(c(\alpha))} \bigg/ \big( z\, x_s (\alpha) \big) = - \frac{p_s}{ z} \frac{\mathcal{C}'(c(p))}{\mathcal{X}'_s(x_s(p))}
\]
where:
- \(\tau_s\) = tax wedge on task \(s \in \{c, m\}\) (cognitive or manual)
- \(x_s(\alpha)\) = effort allocation on task \(s\) for worker type \(\alpha\)
- \(\alpha_s\) = worker skill in dimension \(s\)
- \(z(\alpha)\) = firm productivity from optimal assignment
- \(\mathcal{C}'(c) = 1/u'(c)\) = derivative of inverse consumption utility
- \(\mathcal{X}'_s(x) = -(\zeta/2)\,x^{\zeta-1}\) = derivative of labor disutility cost function, with \(\zeta = 2/\rho\)

A positive wedge \(\tau_s > 0\) can be interpreted as an implicit tax on marginal labor income on task \(s\).

### Alternative Expression
\[
\frac{\tau_s}{1 - \tau_s} = - \frac{z\, \mathcal{X}'_s(x_s(p)) + p_s\, \mathcal{C}'(c(p))}{p_s\, \mathcal{C}'(c(p))}
\]

### Quantitative Form (Linear Consumption Utility)
With \(u(c) = c\) (so \(\mathcal{C}'(c) = 1\)):
\[
1 - \tau_s = \frac{1}{2} \frac{x_s(\alpha)^{\rho-2}}{z(\alpha)\, \alpha_s^\rho}
\]

Taking logs:
\[
\log(1 - \tau_s) \propto -\log z + (\rho - 2)\log x_s - \rho \log \alpha_s
\]

### Interpretation
- **Firm productivity effect**: Workers at better firms (higher \(z\)) optimally face a higher labor wedge.
- **Allocation effect**: If the planner reduces tasks \(x_s\), the labor wedge increases.
- **Skill effect**: Keeping allocations constant, the labor wedge increases when workers are more skilled (higher \(\alpha_s\)).
- **Top earners**: At the optimum, the tax wedge on the dominant skill approaches zero for the highest-skilled workers in that dimension.

### Calibration
With \(\rho = 2.8\):
- \(\zeta = 2/\rho \approx 0.714\)
- \(\rho - 2 = 0.8\)
- \(\kappa = 1/(2\rho) \approx 0.1786\)

## Solver requirements (conceptual)
- **Convex-envelope IC enforcement**: the recommended path enforces incentive compatibility via convexity and monotonicity constraints (e.g., finite-difference operators plus rotated SOC constraints). This keeps the discrete approximation convex and numerically stable.
- **Discrete-arc IC enforcement**: an alternative path enumerates irreducible IC arcs directly; use it when you need to inspect or customize individual IC links at the expense of a larger constraint set.
- **Benchmark without ICs**: allow toggling IC arrays off entirely; with \(z\) fixed at one (or omitted), this replicates the analytic benchmark solution.
- **Other knobs**: the solver should accept density weights, optional productivity grids \((z_{\text{vals}}, z_{\text{dist}})\), an optional `num_disabled` share for disability extensions, and an optional consumption floor \(\underbar{c}\). Keep these aligned with the scenario being run (benchmark/uniform/empirical) and leave `num_disabled` and \(\underbar{c}\) unset unless explicitly testing those extensions.

## Data preparation (price grid pipeline)
- **Purpose**: `data/generate_price_grid.py` wraps `price_kde_module.py` to turn the ACS ability file into an empirical grid \((p_c, p_m, \Pi)\) with metadata that any downstream solver can consume. The canonical call is `python data/generate_price_grid.py --output data/price_grid_default.npz`.
- **Step 1 — load and clean**: read the Stata file (default `data/acs_individual_5pct_tau030_eta11.dta`), keep `a_cognitive`/`a_manual` (or `a_abstract`/`a_routine`) plus weights `perwt`, and drop rows with missing entries.
- **Step 2 — weighted clamping**: with raw abilities and weights untouched, compute the weighted quantile bounds for both dimensions first: sort each ability vector alongside `perwt`, form cumulative weights, and mark the first indices where the cumulative share crosses 5% (lower) and 100% (upper). Record these as \(a_{s,\min}, a_{s,\max}\) for \(s\in\{c,m\}\). Only after both pairs of bounds are fixed do we clamp every observation to its dimension’s \([a_{s,\min}, a_{s,\max}]\), ensuring the same cutpoints feed the subsequent transformation.
- **Step 3 — ability \(\to\) price map**: set \(\kappa = 1/(2\rho)\) (with \(\rho=2.8\), \(\kappa \approx 0.1786\)) and compute \(p_s = \kappa a_s^{-\rho}\) for \(s\in\{c,m\}\). Record pre-reflection bounds \((p_{c,\min}, p_{c,\max}, p_{m,\min}, p_{m,\max})\) and the implied \(\alpha\) ranges for metadata and grid construction.
- **Step 4 — boundary reflection**: mirror the price sample across both axes and all four corners to reduce KDE edge bias. The reflected dataset holds 9× the original weighted observations but preserves the original, unclipped bounds for the target grid.
- **Step 5 — KDE on an explicit grid**: normalize weights and compute a Gaussian FFTKDE with bandwidth \((b_c,b_m)\) (default isotropic \(b_c=b_m=0.03\)). Evaluate the KDE on a padded \(3N\times 3N\) grid (small \(10^{-6}\) padding), then bilinear-interpolate back to an \(N\times N\) target grid with \(p_c\) and \(p_m\) linearly spaced between the pre-reflection bounds (default \(N=50\)). Print Scott’s-rule bandwidth for reference but never override the user-specified bandwidth.
- **Step 6 — normalization and persistence**: renormalize \(\Pi\) to sum to one, clip only numerically tiny negatives (<\(10^{-12}\)), and write an NPZ containing \(\Pi\), \(p_c\), \(p_m\), \(N\), \(\rho\), `bandwidth`, `quantile_lower=0.05`, `quantile_upper=1.0`, and `n_samples`. The raw KDE result also caches to `data/price_grid_cache/price_kde_<hash>.npz` keyed on the config; the NPZ requested via `--output` (e.g., `data/price_grid_default.npz`) is the canonical artifact for subsequent runs.

### Default clamping thresholds
- **Price grid**: lower quantile \(0.05\), upper quantile \(1.0\).
- **Z grid**: lower quantile \(0.01\), upper quantile \(0.99\).

## Data assets (`data/`)
- **Raw ACS sample (`acs_individual_5pct_tau0.dta`)**: contains \(a_c, a_m\) (abilities in \(\alpha\) coordinates), sample weights `perwt`, and firm productivity draws `z_firm_v`. Every downstream object is generated from this file.
- **Guideline: build the price (\(p\)) density \(\Pi\)**
   1. Configure a `PriceKDEConfig` (bandwidth, grid size, quantile clamps, \(\rho\)).
   2. Run `python data/generate_price_grid.py --N <grid> --bandwidth <bw>` or call `run_price_kde_experiment` directly.
   3. The script transforms abilities to prices via \(p_s = \kappa \alpha_s^{-\rho}\), applies weighted KDE, and saves an `.npz` with \(p_c\), \(p_m\), \(\Pi\), and metadata under `data/` (and caches parameter-specific copies under `data/price_grid_cache/`).
- **Guideline: build the firm distribution \(F_z\)**
   1. Configure `ZKDEConfig` (bandwidth, grid size, quantile clamps).
   2. Run the helper in `z_kde_module.py` (either via a short driver script or the REPL) on the same ACS file to compute a weighted KDE over `z_firm_v`.
   3. The output `.npz` contains the grid `z_vals` and density `z_dist`, plus metadata; canonical cache location is `data/z_cache_*` but the final location can be chosen per experiment.
- **Python helpers**: `price_kde_module.py`, `z_kde_module.py`, and `generate_price_grid.py` document the full transformation pipeline and provide both CLI and programmatic APIs. Once these steps are executed, the resulting `.npz` files serve as the terminal data objects fed to downstream solvers.

## Stored vs. plotted variables (transformations)
- **What the solver stores**: the numeric model works in the transformed coordinates \((p,c,\tilde{x})\) where \(p_s = \kappa \alpha_s^{-\rho}\), \(c = u(\text{consumption})\), and \(\tilde{x}_s = x_s^{\rho}\). This keeps IC constraints linear and convexity checks tractable.
- **Forward map (abilities \(\to\) stored vars)**:
  - Prices: \(p_s = \kappa \alpha_s^{-\rho}\) with \(\kappa = 1/(2\rho)\).
  - Consumption node: \(c = u(\bar c)\) where \(\bar c\) is the raw consumption level (e.g., \(u(\bar c)=\bar c\) for \(\gamma=0\), \(u(\bar c)=\log \bar c\) for \(\gamma=1\), CRRA otherwise).
  - Effort nodes: \(\tilde{x}_s = x_s^{\rho}\), i.e., the power-transformed task levels.
- **Backward map (stored vars \(\to\) plotting vars)**:
  - Abilities: \(\alpha_s = (\kappa / p_s)^{1/\rho}\).
  - Consumption levels: \(\bar c = u^{-1}(c)\) (identity for \(\gamma=0\); \(\exp(c)\) for \(\gamma=1\); \((1+(1-\gamma)c)^{1/(1-\gamma)}\) for CRRA).
  - Task levels: \(x_s = \tilde{x}_s^{1/\rho}\).
- **Plots**: every figure in the uniform/empirical scripts first applies the backward map so axes are in \((\alpha_c,\alpha_m)\) and colors reflect \(\bar c, x_c, x_m\) in original units—not the stored \(\tilde{c},\tilde{x}\) nodes. This is crucial for ratio diagnostics such as \(x_s / \alpha_s^{\rho/(\rho-2)}\) in the benchmark checks.

## Section 7 — Bunching detection (implementation checklists)

The quantitative section relies on three complementary diagnostics to flag points where the allocation map loses rank. Every method takes the gridded allocation outputs \((x_c, x_m)\), prices \((p_c, p_m)\), and weights \(\Pi\) from the solver.

### 1) Jacobian determinant (primary geometric test)
- **Interpretation first**: apply the detector to the transformed effort nodes \(\tilde{x}=(\tilde{x}_c,\tilde{x}_m)\) stored by the solver, where \(\tilde{x}_s = x_s^{\rho}\). For \(p = (p_c,p_m)\), form the Jacobian of the transformed allocation map
  \[
  J_{\tilde{x}}(p)=\begin{bmatrix}
  \partial_{p_c} \tilde{x}_c & \partial_{p_m} \tilde{x}_c \\
  \partial_{p_c} \tilde{x}_m & \partial_{p_m} \tilde{x}_m
  \end{bmatrix}.
  \]
  Local injectivity requires \(\det J_{\tilde{x}}(p) \neq 0\). At points where \(\det J_{\tilde{x}}(p)=0\), the map loses rank and distinct types are mapped to the same allocation—this is the “Jacobian-flatness” logic emphasized in the paper. Taking logs highlights orders of magnitude:
  \[
  b(p) = \log_{10}\!\big(|\det J_{\tilde{x}}(p)| + 10^{-12}\big),
  \]
  so \(b(p)<-6\) flags cells where the map is locally singular.
- **Computation (after the interpretation)**: apply centered differences to \(\tilde{x}\):
  - Grid steps \(\Delta_c = p_c[2]-p_c[1]\), \(\Delta_m = p_m[2]-p_m[1]\).
  - First derivatives: \(X_{p_c} \approx \text{diff\_operator}(\tilde{x},1)_\text{central}\!/\Delta_c\), \(X_{p_m} \approx \text{diff\_operator}(\tilde{x},2)_\text{central}\!/\Delta_m\).
  - Determinant: \(\det J = X_{p_c}(\tilde{x}_c)\,X_{p_m}(\tilde{x}_m) - X_{p_m}(\tilde{x}_c)\,X_{p_c}(\tilde{x}_m)\); bunching mask if \(\log_{10}|\det J| < -6\). Visualize `log10.(abs.(det_J) .+ 1e-12)` and compute mass \(\sum \Pi[\text{mask}]\).
  - Edge handling: use forward/backward differences at boundaries (handled in `diff_operator`); treat NaNs from division by \(\Delta\) as non-bunched.

### 2) Euler–Lagrange residual (FOC consistency)
- **Purpose**: verify that allocations satisfy the Euler–Lagrange (EL) equation; large violations mark bunching or numerical slack.

### 3) Neighbor-based bunching scale (local duplication)
- **Purpose**: measure how close each allocation is to its nearest distinct neighbor; near-zero distances indicate local bunching even if derivatives are noisy.
- **Routine**: `get_bunching_scale(xc, xm, i, j; dist=5)` scans a Manhattan neighborhood of radius `dist` around grid point \((i,j)\) and returns \(\min_{(k,l)\neq(i,j)} |x_c(i,j)-x_c(k,l)| + |x_m(i,j)-x_m(k,l)|\).
- **Interpretation**: scale \(< 0.01\) → tight bunching; \(> 0.1\) → separated. The tutorial logs `log10.(bunching_scale + 1e-12)` and can overlay the mask on the Hessian map.
- **Mass**: combine with \(\Pi\) to report the share of types falling below a chosen scale cutoff.

### Usage order and cross-checks
- Run the Hessian determinant mask first; it is the primary geometric detector.
- Use the EL residual to confirm bunching: high residuals (log > -9) indicate FOC violations where types bunch. Both detectors should flag similar regions.
- Apply the neighbor-scale metric to disambiguate thin seams or grid-alignment artifacts and to quantify local duplication radius.
- For Section 7 reporting, compute bunching mass as \(\sum \Pi[\text{mask}]\) for each detector, and store the log-scale grids for plotting in the notebook figures.

### Euler–Lagrange equation (derivation in the no-bunching interior)
Let \(p=(p_c,p_m)\), density \(\rho(p)=\pi(p)w(p)\), and define the indirect utility (the convex potential enforcing IC) in stored units as
\[
U(p) = \tilde{c}(p) - p_c \tilde{x}_c(p) - p_m \tilde{x}_m(p).
\]
In regions with no bunching, \(U\) is \(C^2\) and strictly convex, so we can substitute \(\tilde{c}(p)=U(p)+p_c \tilde{x}_c(p)+p_m \tilde{x}_m(p)\) into the planner’s reduced objective written in the stored variables:
\[
J=\int \rho(p)\Big[\mathcal{C}\big(\tilde{c}(p)\big)+z(p)\big(\mathcal{X}(\tilde{x}_c(p))+\mathcal{X}(\tilde{x}_m(p))\big)\Big]\,dp,
\]
where \(\mathcal{C}=u^{-1}\) and \(\mathcal{X}(\tilde{x})=-\tfrac12 \tilde{x}^{2/\rho}\). Then \(\mathcal{C}'(\tilde{c}) = (u^{-1})'(\tilde{c}) = 1/u'(c)\) captures non-constant \(u\), and \(\mathcal{X}'(\tilde{x}) = -\tfrac1\rho \tilde{x}^{2/\rho-1}\). Ignoring (i) boundary/participation constraints and (ii) the convexity inequality (slack in the interior), consider perturbations \((U+\epsilon \eta, \tilde{x}+\epsilon \xi)\) with compact support and integrate by parts. Stationarity requires
\[
\int \eta\,\big[\rho (\mathcal{C}'(\tilde{c})-\lambda)\big]\,dp + \sum_{s\in\{c,m\}}\int \xi_s\,\big[\rho z \mathcal{X}'(\tilde{x}_s)+p_s\,\rho \mathcal{C}'(\tilde{c})\big]\,dp = 0
\]
for all test functions \(\eta,\xi\). Differentiating the coefficients on \(\xi_s\) w.r.t. \(p_s\) (since \(\tilde{x}_s\) only enters via \(p_s \tilde{x}_s\) in \(\tilde{c}\)) and collecting terms yields the divergence form:
\[
\rho (\mathcal{C}'(\tilde{c})-\lambda) + \partial_{p_c}\!\big(\rho[p_c \mathcal{C}'(\tilde{c}) + z\, \mathcal{X}'(\tilde{x}_c)]\big) + \partial_{p_m}\!\big(\rho[p_m \mathcal{C}'(\tilde{c}) + z\, \mathcal{X}'(\tilde{x}_m)]\big)=0.
\]
Expanding the divergences makes the dependence explicit:
\[
\begin{align*}
0 = & \rho(\mathcal{C}'(\tilde{c})-\lambda) \\
&\quad + (\partial_{p_c}\rho)\big[p_c \mathcal{C}'(\tilde{c}) + z\,\mathcal{X}'(\tilde{x}_c)\big] \\
&\quad + \rho\Big(\mathcal{C}'(\tilde{c}) + p_c\,\mathcal{C}''(\tilde{c})\,\partial_{p_c}\tilde{c} + z\,\mathcal{X}''(\tilde{x}_c)\,\partial_{p_c}\tilde{x}_c + \mathcal{X}'(\tilde{x}_c)\,\partial_{p_c}z\Big) \\
&\quad + (\partial_{p_m}\rho)\big[p_m \mathcal{C}'(\tilde{c}) + z\,\mathcal{X}'(\tilde{x}_m)\big] \\
&\quad + \rho\Big(\mathcal{C}'(\tilde{c}) + p_m\,\mathcal{C}''(\tilde{c})\,\partial_{p_m}\tilde{c} + z\,\mathcal{X}''(\tilde{x}_m)\,\partial_{p_m}\tilde{x}_m + \mathcal{X}'(\tilde{x}_m)\,\partial_{p_m}z\Big).
\end{align*}
\]
For constant \(z\) the \(\partial z\) terms drop; with \(u(c)=c\), \(\mathcal{C}'\equiv 1\) and \(\mathcal{C}''=0\), further simplifying the expression. Discretizing the compact form above with backward/central differences on the price grid gives the residual implemented in `compute_EL_violation`. When bunching occurs, convexity binds and the PDE fails; the residual therefore spikes exactly where the allocation map is non-invertible.

- **Computation and storage (at the end)**:
  - Grid steps \(\Delta_c = p_c[2]-p_c[1]\), \(\Delta_m = p_m[2]-p_m[1]\); density \(\rho\) is taken with respect to \(dp\). If \(\Pi\) is stored as a grid of probability masses (summing to 1), convert to a density via \(\rho=\Pi/(\Delta_c\Delta_m)\). If \(\Pi\) is stored as a density-like object, rescalings cancel as long as \(\rho\) is normalized to integrate to one.
  - Fluxes \(F^1 = \rho\,[p_c g'(\tilde{c}) + z f'(\tilde{x}_c)]\), \(F^2 = \rho\,[p_m g'(\tilde{c}) + z f'(\tilde{x}_m)]\).
  - Divergence using diff_operator (central differences interior, forward/backward at edges): \(\nabla\cdot F = \partial_{p_c}F^1 + \partial_{p_m}F^2\).
  - Residual: \(R = \rho (g'(\tilde{c})-\lambda) + \nabla\cdot F\); visualize \(\log(|R|+10^{-12})\) (natural log). Here \(\lambda\) is the constant promise-keeping multiplier; if duals are unavailable, estimate \(\lambda\) from non-bunching interior grid points where other constraints are slack.
  - **Bunching = EL violation**: High residuals indicate bunching regions where the FOC cannot hold.
  - Thresholds (natural log): \(\log|R|<-14\) FOC satisfied, \(\log|R|>-9\) significant violation (bunching), \(\log|R|>-5\) definite bunching. Boundaries are omitted from the mask.

## Unidimensional Earnings-Only Problem (Referee Response)

This section documents the unidimensional (1D) screening problem that arises when the planner cannot observe individual task outputs \((x_c, x_m)\), only total earnings \(y\). This formulation is the response to Referee Comment #1 in the R3 revision.

### Problem Setup
- **Observability**: The planner observes only total output \(y(\alpha) = \tfrac{1}{2}(x_c(\alpha)^2 + x_m(\alpha)^2)\), not individual task outputs.
- **Worker choice**: Given required output level \(y\), workers choose their optimal task mix \((x_c, x_m)\).
- **Simplification**: Firm heterogeneity is omitted (\(z=1\)) for ease of exposition.

### Planner Problem in Original Coordinates

The planner chooses \(\{(c(\alpha), y(\alpha))\}\) to minimize the resource cost:
\[
\min_{\{c(\alpha), y(\alpha)\}} \int \big(c(\alpha) - y(\alpha)\big) \,d\Phi(\alpha)
\]
subject to:

1. **Incentive compatibility** (all \(\alpha, \hat\alpha\)):
   \[
   V(c(\alpha), y(\alpha), \alpha) \ge V(c(\hat\alpha), y(\hat\alpha), \alpha)
   \]
   where the indirect utility is:
   \[
   V(c(\alpha), y(\alpha), \alpha) = \max_{x_c, x_m} \left\{ u(c(\alpha)) - \kappa \left(\frac{x_c}{\alpha_c}\right)^\rho - \kappa \left(\frac{x_m}{\alpha_m}\right)^\rho \;\Big|\; y(\alpha) = \tfrac{1}{2}(x_c^2 + x_m^2) \right\}
   \]

2. **Participation**: \(V(c(\alpha), y(\alpha), \alpha) \ge \underline{\mathcal{U}}\).

3. **Promise keeping**: \(\int V(c(\alpha), y(\alpha), \alpha) \,d\Phi(\alpha) \ge \mathcal{U}\).

### Derivation of Indirect Utility

**Step 1: Change of variables.** Let \(z_c = x_c^2\) and \(z_m = x_m^2\). The worker's inner problem becomes:
\[
\max_{z_c, z_m} u(c) - \frac{1}{2\rho} \frac{z_c^{\rho/2}}{\alpha_c^\rho} - \frac{1}{2\rho} \frac{z_m^{\rho/2}}{\alpha_m^\rho}
\quad \text{s.t.} \quad y = \tfrac{1}{2}(z_c + z_m)
\]
where \(\kappa = \tfrac{1}{2\rho}\).

**Step 2: FOC with Lagrange multiplier.** Letting \(\lambda\) be the multiplier on the production constraint:
\[
\lambda = \frac{1}{2} \frac{z_s^{\rho/2 - 1}}{\alpha_s^\rho} \quad \text{for each task } s \in \{c, m\}
\]
Hence \(z_s = (2\lambda \alpha_s^\rho)^{2/(\rho-2)}\).

**Step 3: Optimal task allocation.** Substituting into \(2y = z_c + z_m\):
\[
z_c = \frac{\alpha_c^{2\rho/(\rho-2)}}{\alpha_c^{2\rho/(\rho-2)} + \alpha_m^{2\rho/(\rho-2)}} \cdot 2y, \quad
z_m = \frac{\alpha_m^{2\rho/(\rho-2)}}{\alpha_c^{2\rho/(\rho-2)} + \alpha_m^{2\rho/(\rho-2)}} \cdot 2y
\]

**Step 4: Closed-form indirect utility.** Substituting into disutility:
\[
V(c, y, \alpha) = u(c) - \kappa \left(\alpha_c^{2\rho/(\rho-2)} + \alpha_m^{2\rho/(\rho-2)}\right)^{1-\rho/2} (2y)^{\rho/2}
\]

### Transformation to 1D Problem

Define the **effective 1D skill index** \(\theta(\alpha)\) and its inverse \(p\):
\[
\theta(\alpha) = \left(\alpha_c^{2\rho/(\rho-2)} + \alpha_m^{2\rho/(\rho-2)}\right)^{1-\rho/2} \cdot 2^{\rho/2}, \qquad p = \kappa\, \theta(\alpha)
\]

The **transformation from 2D prices to 1D price** is:
\[
p = \kappa \cdot 2^{\rho/2} \left( \left(\frac{\kappa}{p_c}\right)^{2/(\rho-2)} + \left(\frac{\kappa}{p_m}\right)^{2/(\rho-2)} \right)^{1-\rho/2}
\]
where \(p_s = \kappa \alpha_s^{-\rho}\) are the 2D transformed prices. Note: \(\alpha_s^{2\rho/(\rho-2)} = (\kappa/p_s)^{2/(\rho-2)}\) since \(\alpha_s = (\kappa/p_s)^{1/\rho}\).

### Transformed Variables and Resource Costs

Following the existing notation, define:
- **Stored consumption**: \(\tilde{c}(p) = u(c(\alpha))\)
- **Stored output**: \(\tilde{y}(p) = y(\alpha)^{\rho/2}\)

The **resource cost functions** are:
- Consumption: \(\mathcal{C}(\tilde{c}) = u^{-1}(\tilde{c})\)
- Output production: \(\mathcal{Y}(\tilde{y}) = \tilde{y}^{2/\rho}\) (so \(\mathcal{Y}'(\tilde{y}) = \tfrac{2}{\rho}\tilde{y}^{2/\rho - 1}\))

The **indirect utility** in transformed variables:
\[
u(p) = \tilde{c}(p) - p\, \tilde{y}(p)
\]

### Planner Problem in Transformed Coordinates

Minimize resource cost:
\[
\min_{(\tilde{c}, \tilde{y}) \in \mathcal{I}} \int \left( \mathcal{C}(\tilde{c}(p)) - \mathcal{Y}(\tilde{y}(p)) \right) \pi(p)\, dp
\]
with linear constraints:

1. **Incentive compatibility** (all \(p, q\)):
   \[
   \tilde{c}(p) - p\, \tilde{y}(p) \ge \tilde{c}(q) - p\, \tilde{y}(q)
   \]

2. **Participation**:
   \[
   \tilde{c}(p) - p\, \tilde{y}(p) \ge \underline{\mathcal{U}}
   \]

3. **Promise keeping**:
   \[
   \int \big(\tilde{c}(p) - p\, \tilde{y}(p)\big) \pi(p)\, dp \ge \mathcal{U}
   \]

This is a standard 1D Mirrlees problem where only the effective price \(p\) matters, not the higher-dimensional structure \((p_c, p_m)\). The incentive constraints are linear, enabling the same Legendre-transform linearization used in the 2D problem.

### Figure 1: Comparison of 1D vs 2D Solutions
- **Left panel**: Tax level \(T = w - c\) vs labor earnings \(w\). The 2D solution (scatter) and 1D equivalent (solid line) are similar at low earnings but diverge for high earners.
- **Middle panel**: Differences in effective output \(y(\alpha)\).
- **Right panel**: Differences in resources extracted \(y(\alpha) - c(\alpha)\).

### Implementation Notes

**Existing code for 2D→1D transformation** (`src/models/BaselineNonlinearDisability1DModel.jl`, lines 321-327):
```julia
ρ = 2/ζ                                    # Elasticity parameter
κ = 1 / (2ρ)
ac = (pc / κ) .^ (-1/ρ)                   # αc from price
am = (pm / κ) .^ (-1/ρ)                   # αm from price
t = 2ρ / (ρ - 2)                          # Exponent: 2ρ/(ρ-2)
p = (ac .^ t .+ am' .^ t) .^ (1 - ρ/2)   # Effective skill formula
p = vec(2^(ρ/2) * κ * p)                  # Final effective 1D price
```

**Reproducing Figure 1:**
1. Run 2D model: `tax_model_2d = get_baseline_nonlinear_model(ζ, γ, pc, pm, Pi; ...)`
2. Run 1D model: `tax_model_1d = BaselineNonlinear1DModel(pc, pm, Pi, ζ, γ; N_out=N, ...)`
3. Compare:
   - Tax: \(T = w - c\) where \(w = (x_c^2 + x_m^2)/2\) (note: \(z=1\) for 1D)
   - Output: `get_y(tax_model)` returns \((x_c^\zeta + x_m^\zeta)/2\) for 2D, \(x^\zeta\) for 1D

**Key files:**
- `src/models/BaselineNonlinearDisability1DModel.jl` — Full 1D screening implementation
- `src/models/BaselineNonlinearDisabilityModel.jl` — 2D model for comparison
- `examples/experiments_1d.ipynb` — Example 1D experiments
- `experiments/1d_experiment/` — CLI scripts for 1D experiments

### 1D Experiment Setup (N=200 Empirical)

This section documents the main 1D experiment configuration for reproducing results.

#### Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| N | 200 | 2D grid size (200×200 = 40,000 types) |
| M | 50000 | 1D output grid size after transformation |
| dist | empirical | Empirical distribution from `data/price_grid_with_z_N200.npz` |
| gamma (γ) | 0.0 | Linear consumption utility: u(c) = c |
| bw | 0.003 | KDE bandwidth for 2D→1D smoothing |
| U_bar (Ū) | 0.0 | Participation constraint: u_i ≥ 0 for all types |
| U | nothing | No promise-keeping constraint (E[u] ≥ U not imposed) |
| rho (ρ) | 2.8 | Labor supply elasticity parameter |
| zeta (ζ) | 2/ρ ≈ 0.714 | Output transformation exponent |
| kappa (κ) | 1/(2ρ) ≈ 0.179 | Price transformation constant |

#### Utility and Constraints

With γ = 0.0 (linear consumption utility):
\[
u(c, \tilde{x}; p) = c - p \cdot \tilde{x}
\]
where \(\tilde{x} = y^{\rho/2}\) is the transformed output variable.

**Constraints imposed:**
1. **Local IC**: Incentive compatibility between neighboring types on the 1D grid
2. **Participation**: \(u_i \geq 0\) for all types (individual rationality)
3. **No aggregate constraint**: E[u] is free (promise-keeping not imposed)

**Note on budget constraint:** The current formulation does not impose a government budget constraint E[y - c] ≥ 0. This means T(y) = y - c may be negative (transfers) for all types. To obtain positive taxes, either add a budget constraint or set U > 0 to tighten the promise-keeping constraint.

#### Output Variables

- `c_stored`: Consumption level (= c for γ = 0)
- `x_stored`: Transformed output \(\tilde{y} = y^{\rho/2}\)
- `y = x_stored^ζ`: Output/earnings level
- `T(y) = y - c`: Tax schedule (may be negative = transfers)

#### Command

```bash
julia experiments/1d_experiment/solve_1d.jl \
    --dist=empirical \
    --N=200 \
    --M=50000 \
    --gamma=0.0 \
    --bw=0.003 \
    --U_bar=0.0 \
    --output=empirical_1d_N200_M50000_gamma0.jld2
```

#### Plotting Results

```bash
julia experiments/1d_experiment/plot_1d.jl \
    experiments/1d_experiment/empirical_1d_N200_M50000_gamma0.jld2 \
    --plots=all --format=png
```

This generates:
- `tax_schedule.png` — T(y) vs y
- `distribution.png` — π(p) density
- `solution_vs_p.png` — c, y, T, u vs effective price p
- `solution_vs_alpha.png` — c, y, T, u vs effective ability α
