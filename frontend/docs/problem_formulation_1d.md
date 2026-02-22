# 1D Pushforward Planner Problem (KaTeX)

This note states the 1D experiment as an optimization problem in the same transformed variables used by the solver, then adds a paper-consistent formulation with firm productivity \(z\).

## 1) Given Objects (from 2D \(\to\) 1D pushforward)

Given a 2D price grid \((p_c, p_m)\), masses \(\Pi\), and \(\rho>2\), define

$$
\kappa := \frac{1}{2\rho}, \qquad
t := \frac{2\rho}{\rho-2}, \qquad
\alpha_c := \left(\frac{p_c}{\kappa}\right)^{-1/\rho}, \qquad
\alpha_m := \left(\frac{p_m}{\kappa}\right)^{-1/\rho}.
$$

Effective 1D price:

$$
p^{\mathrm{eff}}(p_c,p_m)
= 2^{\rho/2}\kappa\left(\alpha_c^t+\alpha_m^t\right)^{1-\rho/2}.
$$

Then KDE yields a 1D density/mass \(\pi(p)\) on grid points \(p_i,\ i=1,\dots,M\).

## 2) Baseline 1D Problem (current, no \(z\))

Decision variables:

$$
\{\tilde c_i,\tilde x_i\}_{i=1}^M
\quad\text{(and optionally }c_0\text{ if disabled share }d>0\text{).}
$$

Here \(\tilde x\) is the transformed labor-disutility variable used by the solver:
\[
\tilde x = x^\rho,\qquad x=\tilde x^{1/\rho},
\]
so \(\tilde x\ge 0\) and \(\tilde x\)-monotonicity is equivalent to raw-\(x\) monotonicity.

Indirect utility (solver coordinates):

$$
u_i := \tilde c_i - p_i\tilde x_i.
$$

Resource maps:

$$
\mathcal C_\gamma(\tilde c)=
\begin{cases}
\tilde c, & \gamma=0,\\
e^{\tilde c}, & \gamma=1,\\
\left(1+(1-\gamma)\tilde c\right)^{\frac{1}{1-\gamma}}, & \gamma\neq 1,
\end{cases}
\qquad
\mathcal X_\zeta(\tilde x) := -\tilde x^\zeta,\ \ \zeta=\frac{2}{\rho}.
$$

Objective:

$$
\min_{\tilde c,\tilde x,c_0}(1-d)\sum_{i=1}^M \pi_i\Big(\mathcal C_\gamma(\tilde c_i)+\mathcal X_\zeta(\tilde x_i)\Big)+ d\,\mathcal C_\gamma(c_0).
$$

Equivalent integrand form:

$$
\mathcal C_\gamma(\tilde c_i)+\mathcal X_\zeta(\tilde x_i)
= \mathcal C_\gamma(\tilde c_i)-\tilde x_i^\zeta.
$$

Constraints:

$$
\begin{aligned}
u_i &\ge \tilde c_{i-1}-p_i\tilde x_{i-1}, && i=2,\dots,M,\\
u_i &\ge \tilde c_{i+1}-p_i\tilde x_{i+1}, && i=1,\dots,M-1,
\end{aligned}
$$

Adjacent IC implies monotonic \(\tilde x\). For each pair \((i,i+1)\):

$$
p_i(\tilde x_i-\tilde x_{i+1})
\le
\tilde c_i-\tilde c_{i+1}
\le
p_{i+1}(\tilde x_i-\tilde x_{i+1}),
$$

so with \(p_{i+1}>p_i\), feasibility requires \(\tilde x_i\ge \tilde x_{i+1}\). Hence \(\tilde x\) is nonincreasing in \(p\) (and nondecreasing in underlying skill \(\alpha\), since \(p\propto \alpha^{-\rho}\)).

plus optional:

$$
u_i \ge \underline U \ \ (\text{outside option}),\qquad
\tilde c_i \ge \underline c \ \ (\text{consumption floor}).
$$

Promise-keeping (if \(U\) is active):

$$
(1-d)\sum_{i=1}^M u_i\pi_i + d\,c_0\sum_{i=1}^M \pi_i
\ge U\sum_{i=1}^M \pi_i.
$$

Disabled block (if \(d>0\)): \(u_i\ge c_0\) and \(c_0\ge \underline c\) when floor is active.

## 3) 1D Problem with \(z\) (paper-consistent extension)

### 3.1 Planner objective with \(z\)

Following the paper’s transformed objective, \(z\) multiplies task/resource term(s), not IC utility:

$$
\min \int \left[\mathcal C_\gamma(\tilde c(p)) + z(p)\,\mathcal X_\zeta(\tilde x(p))\right]\pi(p)\,dp.
$$

So in discrete form:

$$
\min_{\tilde c,\tilde x,c_0}(1-d)\sum_{i=1}^M \pi_i\Big(\mathcal C_\gamma(\tilde c_i)-z_i\,\tilde x_i^\zeta\Big)+ d\,\mathcal C_\gamma(c_0).
$$

All IC/outside/promise constraints remain unchanged because they depend on

$$
u_i=\tilde c_i-p_i\tilde x_i,
$$

not directly on \(z_i\).

### 3.2 If \(z\) remains stochastic conditional on \(p\)

If \((z_k,\omega_{ik})\) is the conditional distribution \(z\mid p_i\), objective is

$$
\sum_{i=1}^M \pi_i\left[
\mathcal C_\gamma(\tilde c_i)
-\left(\sum_k \omega_{ik}z_k\right)\tilde x_i^\zeta
\right].
$$

Define \(\bar z_i:=\mathbb E[z\mid p_i]=\sum_k\omega_{ik}z_k\), then this is exactly

$$
\sum_i \pi_i\left[\mathcal C_\gamma(\tilde c_i)-\bar z_i\tilde x_i^\zeta\right].
$$

## 4) Matching \(z\): positive vs negative sorting

Let \(a_i:=\tilde x_i^\zeta\). For fixed \((\tilde c,\tilde x)\), the matching-dependent part of the objective is

$$
J_{\mathrm{match}}(\sigma)=-(1-d)\sum_{i=1}^M \pi_i\, z_{\sigma(i)}\, a_i.
$$

So minimizing \(J_{\mathrm{match}}\) is equivalent to maximizing \(\sum_i \pi_i z_{\sigma(i)}a_i\). Since \(a_i\) is monotone in \(i\), the optimum over couplings is an extremal monotone coupling (rearrangement inequality):

1. **Current sign in the planner objective** (\(-z_i a_i\)): optimal is **positive sorting** (high \(z\) with high \(a_i\)).
2. **If sign were reversed** (\(+z_i a_i\)): optimal is **negative sorting** (high \(z\) with low \(a_i\)).

This is exactly your point: with monotone \(\tilde x\), the \(z\)-matching step collapses to choosing one of the two monotone couplings.

### Practical update rule

1. Compute \(a_i=\tilde x_i^\zeta\).
2. Sort \(i\) by \(a_i\) using \(\pi_i\)-weighted quantiles.
3. Map \(z\)-quantiles in the same order (positive) or reverse order (negative), depending on the sign convention.
4. Re-solve and iterate if using endogenous matching updates.

Current frontend implementation for 1D uses a fixed one-time assignment before optimization:

1. Sort \(p\) ascending.
2. Assign high \(z\) mass to low \(p\) mass (negative sorting in \(p\)).
3. Keep assigned \(z_i\) fixed during `iterate!`.
