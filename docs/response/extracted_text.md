# Bunching Taxing - Response to Reviewer (R3) - Extracted Text

## Page 1

Bunching and Taxing Multidimensional Skills
Resubmitted to Econometrica
1


---

## Page 2

Response to Referee # 3
Summary of Main Changes
The revised paper is a signiﬁcant revision of the original paper. We ﬁrst summarize main changes.
1. Optimal tax formula with equality that accounts for global incentive compatibility.
The main technical diﬃculty of our multidimensional optimal taxation problem is that it
leads to a non-standard optimization or calculus of variations problem where there is an
additional global constraint −the indirect utility function has to be convex to be globally
incentive compatible. One of the main theoretical results of the original submission was
an optimal tax formula in terms of stochastic dominance to account for convexity and thus
global incentive compatibility. The Referees point out that this result has a drawback that
stochastic dominancy, representing the global tradeoﬀs, is not used in the optimal taxation
literature and that optimal taxation conditions are usually written as equalities representing
local tradeoﬀs.
In the revision, we derive a completely new result −a multidimensional taxation formula
with equality (Theorem “General Optimal Tax Formula” in Section 4.3) accounting for
global incentive constraints. This optimal tax condition has an additional measure that
aggregates the corrections across all directions to ensure that the indirect utility function is
convex. Moreover, we show how this measure results in modiﬁed generalized social welfare
weights. We are very pleased with this new theorem as we were not able to derive a similar
formula prior to the original submission.
2. The core of the paper is bunching (as without bunching the problem essentially becomes
a multivariable calculus extension of one-dimensional results). In the original submission,
we developed quantitative methodology to fully solve the multidimensional problem with
bunching that allowed to identify new patterns of nuanced bunching, in particular, in the
targeted region. At the same time, the Referees correctly point out that it was not clear
1


---

## Page 3

how theoretical results were used for quantitative analysis.
The revised paper now ex-
plicitly shows the value of the theoretical analysis in identifying bunching regions. While
previously we identiﬁed by brute force the region of bunching, we now also use two methods
based on the theoretical analysis to establish bunching. The results are presented in Section
7.2 of the paper.
• First, we analyze the determinant of the Hessian matrix of the indirect utility function
(that governs the convexity of the indirect utility function) to identify bunching.
• Second, we identify bunching using Corollary 3 −the multidimensional optimal tax
formula without bunching.
• We note that the underlying problem is a large-scale numerical optimization problem
(with 1.6 billion constraints in the original problem). Therefore, quantitative precision
is not just a technical curiosity but is essential in identifying the regions and the precise
nature of bunching, especially in the regions of targeted bunching. Thus using two new
methods, grounded in the theoretical results, provides a comprehensive approach to
characterize the bunching patterns that emerge in the quantitative model.
3. As the Referees pointed out, the original submission made several assumptions that appear
restrictive compared to optimal taxation literature.
• On the theoretical side, the Referees pointed out that it would be beneﬁcial to re-
move the participation constraints which are less standard in optimal taxation. The
participation constraints are now removed in the revised version.
• On the quantitative side, we show our results are robust to:
(a) the curvature in utility from consumption;
(b) diﬀerential Pareto weights;
(c) curvature on the production technology;
(d) curvature on the disutility from work;
(e) changes in the ﬁrm distribution.
2


---

## Page 4

4. We now provide an explicit implementation of the planner allocation with a tax system that
depends on income and line of work in Section 7.2. We also solve the model when only earn-
ings is observed.
3


---

## Page 5

Referee Comment # 1. The authors assume that manual and cognitive task output by each
worker is publicly observable. A direct consequence of this assumption is the fact that the imple-
mentation of the optimal allocation requires optimal taxes that depend on each worker’s manual
and cognitive task output. In reality, such taxes do not exist (perhaps because it is very hard for
governments to tell a worker’s task outputs apart). This point does not necessarily take away
from the progress the authors have made in tackling multidimensional screening problems; how-
ever, it raises questions about the applicability to income taxation in its current form. I do not
have a precise suggestion about how to handle this comment. My preferred option would be to
assume that manual and cognitive task output are unobservable to the government (and ﬁrms if
this makes the analysis easier) and that the government only observes and taxes worker income
as in Mirrlees (1971). I understand that this new informational structure changes the planning
problem (fundamentally) and probably makes an already hard problem even harder to solve. An
alternative could be to keep the assumption that task outputs are observable by the government, so
keep the planning problem unchanged and see how close conditioning taxes on task intensity via
income taxes that depend on occupations gets the planner in terms of implementing the optimal
allocation.
Response: This is an important point. In response to the Referee’s comment, we now: (1)
provide an explicit implementation of the planner allocation, and (2) also solve the problem
where the manual and cognitive task input are unobservable to the government.
• We now provide an explicit implementation of the planner allocation with a tax system that
depends on income and line of work in Section 7.2. First, we constructively show that the
optimum is implementable through a tax system over task inputs x. For completeness, we
present this construction below. Since the eﬀective skill index X = x2
c + x2
m determines
worker wages w(X) where w is strictly increasing (Section 5), there is a one-to-one mapping
between the skill index x2
c + x2
m and earnings w. Therefore, there is a one-to-one map
between (w, xm/xc) and (xc, xm). Since the optimum is implementable by a tax function
4


---

## Page 6

T(xm, xc) it is also implementable by a tax function ˆT(w, xm/xc) that is only a function of
earnings w and line of work xm/xc.
In order to show that the optimum is implementable by a tax function T(xm, xc), we con-
struct an implementation of the optimum through a tax system. Let {c(α), x(α)} denote
the solution to the planning problem.
We ﬁrst note that the consumption allocation depends on type α only through the allocation
of tasks x(α).
If x(α) = x(ˆα) while c(α) > c(ˆα), worker ˆα would pretend being type
α to attain more consumption for identical task inputs and the planner allocation is not
incentive compatible. The consumption allocation can thus be written as a function of the
task inputs c(α) = ˜c(x(α)), where the domain of the consumption function is ﬁnite and
given by X := ∪α{x(α)}.
The consumption function increases in both cognitive and manual task inputs as the tax
system has to reward workers for providing higher levels of task inputs. Suppose xc(α) =
xc(ˆα), xm(α) > xm(ˆα) while c(α) ≤c(ˆα). In this case, worker α reports ˆα, so the planning
allocation is not incentive compatible.
While the consumption allocation function ˜c has a ﬁnite domain, we next extend it to all x
such that xc ≥min
α∈A xc(α) and xm ≥min
α∈A xm(α). For all such task inputs, deﬁne
ˆc(x) := max
x′≤x ˜c(x′)
(1)
subject to x′ ∈X if the maximizer exists and ˆc(x) = 0 otherwise. We also set ˆc(x) = −∞
for all x outside the domain. We deﬁne the tax system T(x) over the same values of x as:
T(x) = w(x) −ˆc(x).
(2)
Proposition 1. Tax system T implements the planner allocation.
Proof. In order to establish the result, we show that workers of skill α indeed choose the
allocation for worker α in the planner allocation.
The problem of worker α given the tax system T is to choose the level of cognitive and
5


---

## Page 7

manual task inputs x to solve:
max
x
u(c) −v
xc
αc

−v
xm
αm

(3)
subject to the constraint c ≤w(x) −T(x) = ˆc(x). The problem can thus be written as:
max
x
u(ˆc(x)) −v
xc
αc

−v
xm
αm

.
(4)
Choosing cognitive and manual task inputs below their minimum would be suboptimal as the
worker pays inﬁnite taxes. We thus restrict attention to task inputs x ≥
 min
α xc(α), min
α xm(α)

.
We next show that workers choose a task allocation x ∈X. By contradiction, suppose that
the worker instead chooses an allocation ˆx /∈X. Hence, the worker attains consumption
ˆc(ˆx), which by the deﬁnition of the consumption allocation function is given by:
ˆc(ˆx) = max
x′≤ˆx ˜c(x′)
(5)
subject to x′ ∈X. Since ˆx /∈X, the worker can do better by reducing their work eﬀort
choosing x ∈X that delivers the same consumption level. The worker consumes the same,
exerting less eﬀort. As a result, we restrict the choice to x ∈X without loss.
Worker α chooses the optimal bundle of task inputs x ∈X, which boils down to choosing
x such that for all x′ ∈X:
u
 ˜c(x)

−v
xc
αc

−v
xm
αm

≥u
 ˜c(x′)

−v
x′
c
αc

−v
x′
m
αm

(6)
By deﬁnition of the consumption allocation function over the domain X it follows that this
is equivalent to:
u
 c(α)

−v
xc(α)
αc

−v
xm(α)
αm

≥u
 c(α′)

−v
xc(α′)
αc

−v
xm(α′)
αm

(7)
for all α′ ∈A. That worker α optimally chooses allocation (c(α), x(α)), implementing the
planner allocation, then follows from the incentive constraints.
• Second, we also solve the model when only earnings is observed. We consider the planning
problem when the planner cannot observe output for each task, but does observe total
6


---

## Page 8

individual output. This setup simpliﬁes the planning problem to a one-dimensional problem.
Since this argument does not depend on the presence of ﬁrm heterogeneity, we omit it for
ease of exposition. We formulate the planner problem, show that it boils down to a one-
dimensional screening problem, and then solve the one-dimensional Mirrlees problem to
compare the results to the two-dimensional problem.
The planner chooses {(c(α), y(α))} to maximize:
Z
V (c(α), y(α), α)π(α)dα
(8)
where the indirect utility is given by:
V (c(α), y(α), α) = max
xc,xm u
 c(α), xc(α)/αc, xm(α)/αm

(9)
subject to y(α) = 1
2
 xc(α)2 + xm(α)2
. The planner stipulates a level of total output y(α)
to be produced by type α; the individual chooses their optimal task input mix in order
to generate this output level. The planner maximization problem is subject to incentive
constraints:
V (c(α), y(α), α) ≥V (c(α′), y(α′), α),
(10)
for all workers (α, α′), and a resource constraint R
(c(α) −y(α)) π(α)dα ≤0.
We next show this problem can be recast as a unidimensional screening problem by solving
for the indirect utility. The indirect utility of the agent is:
V (c(α), y(α), α) = max
xc,xm c −κ
xc
αc
ρ
−κ
xm
αm
ρ
(11)
subject to y(α) = 1
2
 xc(α)2 + xm(α)2
.
We change variables such that zc = x2
c and zm = x2
m to write the problem as:
max
zc,zm c −1
2ρ
z
ρ
2c
αρ
c
−1
2ρ
z
ρ
2m
αρ
m
(12)
subject to y = 1
2
 zc + zm

and κ =
1
2ρ. Letting λ be the multiplier on the individual
production constraint, the optimality conditions give λ = 1
2
z
ρ
2 −1
s
αρ
s
for each task s ∈{c, m},
7


---

## Page 9

and hence zs = (2λαρ
s)
2
ρ−2. Substituting into the production technology we obtain 2y =
(2λ)
2
ρ−2  α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m

or equivalently
2y
α
2ρ
ρ−2
c
+α
2ρ
ρ−2
m
= (2λ)
2
ρ−2. In turn, this implies that we
can write the optimal choices for zc and zm as:
zc =
α
2ρ
ρ−2
c
α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
2y
and
zm =
α
2ρ
ρ−2
m
α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
2y
We substitute the optimal choices for zc and zm into the expression for the disutility of work
to obtain
1
2ρ
z
ρ
2c
αρ
c
+ 1
2ρ
z
ρ
2m
αρ
m
= 1
2ρ
α
ρ2
ρ−2−ρ
c
+ α
ρ2
ρ−2−ρ
m
 α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
 ρ
2
(2y)
ρ
2 = 1
2ρ

α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
1−ρ
2(2y)
ρ
2,
which gives the indirect utility function as:
V (c(α), y(α), α) = c −κ

α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
1−ρ
2(2y)
ρ
2
(13)
This transforms the planning problem to a unidimensional screening problem where the
eﬀective heterogeneity is
 α
2ρ
ρ−2
c
+ α
2ρ
ρ−2
m
1−ρ
22
ρ
2 = θ. One can solve this problem using the
tools for unidimensional screening problems. What matters is the individual skill index θ,
not the higher-dimensional underlying structure.
• We compute the solution to this variant of the multidimensional taxation problem and
contrast the solution to the results for the empirically relevant model.
The results are
displayed in Figure 1. The left panel of Figure 1 shows the implied tax level (vertical axis)
as a function of labor earnings (horizontal axis) in both the multidimensional taxation model
(the scatter plot) and the unidimensional equivalent (solid orange line). This shows that
the tax function is similar at the lower end of the distribution but tax levels are larger for
the high earners in the multidimensional screening environment.
The middle panel shows the diﬀerences in the eﬀective output of a worker, y(α) = 1
2z(α)(xc(α)2+
xm(α)2), while the right panel shows the diﬀerences in the resources extracted y(α) −c(α).
Referee Comment # 2.
The physical production environment is quite involved relative to
the benchmark optimal tax model of Mirrlees (1971), in which each worker produces output ac-
cording to x = αl, which is also worker’s income to which the income tax is applied. And in
8


---

## Page 10

Figure 1: Comparison to One-Dimensional Problem
Figure 1 illustrates bunching in the baseline model.
order to solve this more involved model, the authors make some strong assumptions (no comple-
mentarity between manual and cognitive tasks in production, multiplicative production between
worker-coworker skills and ﬁrm productivity). It is not clear to me if this complicated production
structure is needed/helpful in solving the problem or it is included to take the model closer to data
in certain dimensions. I am wondering if they could solve a Mirrleesian model in which production
unit is a single worker (no ﬁrms) who produces two tasks, manual and cognitive, and combines
these (with or without complementarity between two tasks) to produce output. This would also be
useful in terms of seeing which (if any) of their quantitative results depend on the structure with
these stylized production teams and which are more general.
They also assume a utility speciﬁcation that is linear in consumption and isoelastic and sep-
arable in disutility from manual and cognitive eﬀort. Since the paper suggests a new solution
method for a class of important problems, it would also be useful to discuss if their method can
handle more general preferences as well.
Response: We agree with the Referee that we could have a linear primitive technology instead,
and we show the results with this primitive technology below. The main reason for introducing a
more complicated production structure is that it allows to speak to broader audience who often
views nonlinear optimal taxation models as too stark and stylized. We would like to appeal to
a more general audience and to the labor market literature who likes to see where production
comes from, which is why we microfound the production technology at a cost of having another
9


---

## Page 11

section and introducing a matching problem. At the same time, we are very sympathetic to the
point of view of the Referee.
• The matching of co-workers into teams is indeed introduced to ﬁt the data, and introduce
a scope for worker, coworker and ﬁrm eﬀects in determining wages as emphasized by the
modern labor literature. We show below that the results are robust with respect to the
power of the disutility component and production technology.
We solve the problem that the Referee posits and use it as a benchmark for sensitivity analysis.
• Numerically, to answer this question we conducted extensive robustness exercises with re-
spect to the speciﬁcation of the model which includes the model with a single worker that
produces output using two tasks that combine linearly to produce output. By varying the
production technology both in the quantitative setting as well as in a simple benchmark
economy, we show that our results on bunching are robust across settings.
The simple
benchmark economy is identical to the empirically relevant model except for (a) there is
no ﬁrm heterogeneity, and (b) worker types p are uniformly distributed on [0.5, 1.0]2, or
p ∼U([0.5, 1] × [0.5, 1]).
• Power of Disutility Component and Technology. We analyze the sensitivity of our numeri-
cal results with respect to changes in the curvature with respect to both the disutility for
labor supply and the production technology in a simple baseline economy and the empiri-
cally relevant economy in Sections 5 to 7.
We consider the planning problem in Section 3.2, with a slight generalization of the resource
cost of providing disutility to X(xs(p)) = −1
2xs(p)
φ
ρ .
The baseline calibration features
ζ = φ
ρ = 2/2.8. We consider variations where ζ ∈{2/5, 2/3, 2/2.8, 2/2.5}. This corresponds
to making labor supply less elastic (lower values for ζ), and more elastic. These variations
simultaneously correspond to changes in the labor supply elasticity ρ and in the power of
the production technology φ as ζ = φ
ρ. As a result, it contains the cases with a linear
production technology when φ = 1.
10


---

## Page 12

Figure 2 shows our numerical ﬁndings for the simple baseline economy. As labor becomes
more inelastic the allocation of cognitive and manual labor inputs compresses, that is, puts
the allocations closer towards the origin. The middle and right panel, however, show that
the bunching patterns are largely invariant to the choice of the labor supply elasticity.
Figure 3 next analyzes the sensitivity of our numerical results to changes for the empiri-
cally relevant economy. For the empirically relevant economy, the allocation patterns are
remarkably similar, where the allocation of cognitive and manual labor inputs compresses
as labor becomes more inelastic. The middle and right panel show that the bunching region
slightly increases as labor becomes more inelastic and it becomes more costly to separate
types.
• Project Distribution. We next analyze the sensitivity of our numerical results with respect
to changes in the distribution of projects.
In the baseline simple economy, there is no
heterogeneity in projects, and the project value is normalized to one. In the sensitivity
analysis, projects are uniformly distributed between 1 −∆and 1 + ∆. We consider ∆∈
{0.00, 0.01, 0.05, 0.10, 0.15, 0.20, 0.25}.
The results are presented in Figure 4 and Figure 5.
First, Figure 4 shows results for
∆∈{0.00, 0.01, 0.05, 0.10}. As ∆increases, the allocation features higher levels of allo-
cations for higher skill types. The beneﬁt of higher task allocations for high skill individ-
uals is greater due to the complementarity with the high project values. This is seen by
the upper bounds on both task allocations increasing. The middle and right hand panel
display that the pattern of bunching is largely invariant to changes in the range of the
productivity distribution in terms of rank coordinates. We observe that correspondingly
the levels at which there is bunching varies. The same pattern continues in Figure 5 for
∆∈{0.00, 0.15, 0.20, 0.25}.
Figure 6 displays the sensitivity of our numerical results to changes in the distribution of
ﬁrms for the empirically relevant economy. In this case, the ﬁrm distribution is given by
a mixture of the empirical project distribution and a uniform distribution over the worker
11


---

## Page 13

type space. The mixture probability on the uniform distribution is parameterized by ∆,
and we consider ∆∈{0.00, 0.1, 0.3, 0.5} in Figure 6. In this case, we see that both the
allocations and the bunching regions are largely invariant to the changes in the project
distributions. In this case, the range of the project values is unaltered, and the variation ∆
merely captures reversion to the mean, compressing the distribution of project values.
• We show that the results also apply with more general concave preferences for consumption
and diﬀerent Pareto weights in response to Referee Comment 3.
• We next discuss the of assumptions that we are working with, and why they are used.
– First, we require that the constraint set is convex in a transformed formulation of the
planning problem. One can use several diﬀerent sets of assumptions with respect to
the original utility function, for example, the set we use in the paper, to ensure this.
The multidimensional taxation problem in its original form typically does not give
a convex constraint set. To see this, we examine incentive constraints for a general
utility function fα(X) = u(c, xc/αc, xm/αm) with X = (c, xc, xm) so that the incentive
constraints can be written as:
fα(Xα) −fα(Xα′) ≥0,
where Xα represents the vector (c(α), xc(α), xm(α)), and Xα′ represents the vector
(c(α′), xc(α′), xm(α′)).
The left-hand side of the inequality must be a concave function of Xα and Xα′. By
ﬁxing Xα′, fα(Xα) has to be concave. Conversely, by ﬁxing Xα, −fα(Xα′) has to be
concave, which implies fα(Xα) has to be convex. The only function that is simultane-
ously convex and concave is a linear function in Xα. This argument demonstrates that
in the transformed formulation of the planning problem, the transformed preferences
have to be linear with respect to the transformed decision variables.
Provided that the constraint set is convex, we observe that the characterization of
the solution in Section 4 continues to apply.
Formally, this only requires that the
12


---

## Page 14

production technology in expression (11) is suﬃciently smooth.
If there is a local
minimum, these conditions need to be satisﬁed.
In particular, this will hold for a
global minimum.
– Second, we make assumptions to ensure that the objective function is strictly convex
in transformed (p) space. These assumptions ensure that we have a unique global
minimum. In this case, we know that if our algorithm converges to a solution candidate,
we know we have characterized the unique global minimum.
– Third, we make assumptions to ensure that the objective function becomes separable
in its arguments. We make this assumption in order to ensure that we can characterize
the numerical solution at very high precision.
Referee Comment # 3. This is a clariﬁcation point. The paper assumes Utilitarian social wel-
fare with equal weights. Combined with the assumption of linear utility, this implies there should
be no taste for redistribution (since marginal social utility of an additional dollar is constant and
equal across workers). But then why do we need taxation at the ﬁrst place? Isn’t the equilibrium
of this economy eﬃcient?
Response:
• Given the Referee’s comments we now realize that indeed the issue of redistribution needs
clariﬁcation.
We ﬁrst note that even in a fully linear case there is a tension between resource extrac-
tion and incentive constraints. That is, the incentive constraint generically binds in that
setting. Otherwise, the high skilled agents would choose not to work and consume zero by
pretending to be the lowest type. More broadly, revenue maximization is a stand-in for
redistribution motives with the idea that the planner extracts revenues and then uses them
for redistribution. Of course, the Referee is correct that if we add curvature in the utility
and/or non-utilitarian weights, then there is also a direct reason for redistribution (or for
13


---

## Page 15

insurance for the case with curvature in consumption). We next show that our results are
robust to adding these considerations.
• The formulation of our planning problem is to minimize the resource costs of providing
a level of welfare to workers U. This corresponds to maximizing excess resources. These
resources can be used to maximize the welfare of ﬁrm owners (when the planner is concerned
with the welfare of project owners), to sustain proﬁts levels of project owners compared to
the positive economy, so as to not make ﬁrm owners worse oﬀ, or to ﬁnance government
expenditures. Exactly by focusing on the cost minimization problem we are not required
to take on stance on this. In fact, this is one of the reasons why we chose to work with the
resource cost minimization problem.
• Pareto Weights. To further answer the Referee’s comment, we analyze the sensitivity of our
numerical ﬁndings to variations in Pareto weights. The results are robust to the choice of
Pareto weights. More strongly, we argue that our quantitative results are invariant within a
large class of Pareto weights. To see this, we note that numerically we minimize the resource
cost only subject to the incentive constraints. We thus solve a relaxed problem, that is,
a problem without the promise-keeping constraint. The solution to the relaxed program
we obtain induces ex-ante welfare given by the left-hand side of the the promise-keeping
constraint (13). This implied ex-ante welfare value varies with the weights g(p), but does not
change the allocation in this sequential procedure, as long as the promise-keeping constraint
is indeed slack, i.e. R
(c(p) −pcxc(p) −pmxm(p))π(p)dp ≥U. Alternatively phrased, for
each relaxed problem that we solve, there exists a set of promised values and Pareto weights
such that the relaxed solution solves the planning problem.
• Concave Utility from Consumption. We next show that the bunching pattern is not driven
by the motives that we shut down in the numerical analysis for presentational purposes.
We ﬁrst show that bunching patterns are robust to including curvature in the utility from
consumption. Speciﬁcally, we analyze the sensitivity of our quantitative results with respect
to changes in the consumption utility curvature for a simple benchmark economy as well as
14


---

## Page 16

for the empirically relevant model in Section 6 and Section 7. Under the baseline calibration,
we adopt a power speciﬁcation for consumption utility with the coeﬃcient of relative risk
aversion γ = 0. We next display the quantitative results for γ ∈{0, 0.25, 0.5, 0.75}.
The sensitivity results for the simple benchmark model are presented in Figure 7. As the
curvature in the utility from consumption increases, the task allocation is shifted towards
more asymmetric allocations, meaning that agents are asked to supply either great eﬀort in
cognitive tasks, or great eﬀort in manual tasks, but not in both. Moreover, the eﬀort asked
to be supplied by bluntly bunched types increases. The middle and right panel display the
changes in the pattern of bunching. Relative to the prior cases, the types that are bluntly
bunched are unchanged, while the targeted bunching region slightly increases in size. More
asymmetric types tend to be bunched less as the curvature of the edge of the target bunching
region increases.
The same forces are present in the empirically relevant model, for which we show the
sensitivity analysis in Figure 8. We ﬁnd that the task allocation is also shifted towards
more asymmetric allocations and that the eﬀective task inputs supplied by bluntly bunched
types increases. In this case, we see no change in the bunching regions in the middle and
right panel of Figure 8. In sum, the bunching pattern is robust with respect to the curvature
in the utility function.
• Logarithmic Utility from Consumption. Finally, we examine the case with log preferences
for consumption and show that bunching is generic also in this setting.
We evaluate
bunching patterns in the empirically relevant model with a fraction of disabled individ-
uals δ = {0.01, 0.05, 0.10, 0.20}.1
The results are displayed in Figure 9. The bunching region increases somewhat as the frac-
tion of disabled individuals increases, or equivalently, as the fraction of productive members
decreases. This eﬀectively increases the production demands for productive workers. In
particular, targeted bunching increases as the bunching region predominantly increases due
1For reference, the estimates of adults with severe disability in the United States is assessed to be about 17
percent (see, for example, Table 1 in Golosov and Tsyvinski (2006) based on McNeil (1997)).
15


---

## Page 17

to bunching at the edges of the type space.
Referee Minor Comment # 1. Until I got to Section 5 “Positive Economy” where equilibrium
notion is described, I thought ﬁrms were passive (as in Mirrlees, 1971). I thought so because in
the planner’s problem outlined in Section 3, there are no incentive constraints for ﬁrms. But
upon reading Section 5, I realized that ﬁrms make input decisions and possibly make proﬁts in
equilibrium. Am I correct in thinking that there are no incentive constraints for ﬁrms because their
incentives are completely aligned with the planner’s? This is implicitly mentioned in the paper
since the authors say that equilibrium and optimal assignments coincide, but it would be useful
to point this out explicitly. Relatedly, I think the readers may beneﬁt if the notion of equilibrium
was introduced earlier in the paper.
Response: The Referee is correct −everything is observable on the ﬁrm side.
• Indeed, ﬁrms make input decisions and it is correct that there are no incentive constraints
for ﬁrms in our setting. This, however, is because ﬁrms do not have any private information.
– On the worker side, the worker’s eﬀective eﬀort in a task ℓs is not observed, and hence
the disutility is not directly observed. While the worker’s eﬀective production input
xs = αsℓs is observed, it is not known whether the eﬀective input is driven by skills
αs or eﬀorts ℓs. From the planner’s perspective there are two unknowns for a single
observable. This gives rise to private information of the worker.
– On the ﬁrm side, we assume ﬁrm output and input are both observed. That is, the plan-
ner observes both y and (x1, x2). For a given team production technology y(x1, x2, z)
that is strictly increasing in the project value z, as our production technology in (4),
it immediately follows that z can be directly inferred. From the planner’s perspective
there is a single unknown z, and a single equation to pin this down.
• We also want to clarify that Proposition 1 characterizes the optimal assignment for the
planner problem as self-sorting of workers and positive sorting between the project value
16


---

## Page 18

and the team quality. In the equilibrium characterization we indeed note that this charac-
terization holds true for the positive economy as well. However, we note that the optimal
assignment is not identical in the planner and positive economy, because the distribution of
worker task allocations x diﬀers between the two assignment problems. Since the marginal
distributions are not the same, the assignment is strictly speaking not the same. However,
the qualitative characterization of the assignment problem is identical.
• Regarding the placement of the notion of equilibrium. We are very sympathetic to the
Referee’s point that it may be moved earlier in order to clarify that ﬁrms make input
decisions. At the same time, it would then be a bit more removed from the positive economy
and the implementation that we now present in Section 7. On balance, we decided to clarify
the observability assumption for the ﬁrms explicitly in footnote 3 so that it does not require
the full spelling out of equilibrium until we get to the positive economy.
Referee Minor Comment # 2. My understanding is that ﬁrms may make positive proﬁts in
(optimal tax) equilibrium. If so, what happens to these proﬁts? Given that these are pure proﬁts,
it would be optimal to tax them away given that the planner only values welfare of workers. Is
this the case? More generally, is it obvious that the society should not care about the welfare of
ﬁrm owners?
Response: Firms make proﬁts in the positive economy as well as the optimal tax equilibrium.
We agree with the Referee that it is not immediate that society should not care about the welfare
of ﬁrm owners, and that proﬁts should optimally be taxed away. Under the baseline speciﬁcation,
however, these considerations do not matter for optimal tax policy design and bunching at the
optimal solution. To see this, we make the following observations:
• The formulation of our planning problem is to minimize the resource costs of providing a
level of ex-ante welfare to workers U. This corresponds to maximizing excess resources.
These resources can be used to maximize the welfare of ﬁrm owners (when the planner is
17


---

## Page 19

concerned with the welfare of project owners), to sustain proﬁts levels of project owners
compared at the positive economy level, so as to not make them worse oﬀ, or to ﬁnance
government expenditures. Exactly by focusing on the cost minimization problem we are
not required to take on stance on this. In fact, this is one of the reasons why we chose to
work with the resource cost minimization problem.
• Moreover, to understand the importance of project heterogeneity and ﬁrm proﬁts on the
optimal taxation results, we analyze the robustness of our quantitative results by comparing
the baseline results to the results in a setting without project heterogeneity. We conduct this
robustness analysis both for the simple benchmark model and for the empirically relevant
model that we analyze in Section 5 and Section 6. We discuss the results to this sensitivity
analysis in response to Referee Comment 2.
Referee Minor Comment # 3. There are no explicit decentralizations of the optimal allocation
via taxes in the paper. I think given that neither the positive economy (equilibrium) nor the tax
instruments are standard, such an explicit implementation of the optimal allocation would be quite
useful.
Response: We agree with the Referee and developed a full implementation, which we have
discussed in response to Referee Comment 1. The implementation is such that it requires a tax
function T(w, xm/xc) that depends on individual earnings w and line of work xm/xc.
Referee Minor Comment # 4. Finally, I found the introduction to be quite repetitive. The au-
thors give a succinct summary of results until paragraph no. 7. With that paragraph, they promise
to give more details in what follows, which they do to some extent, but they also repeat most of
what they say in the ﬁrst six paragraphs. The introduction could be signiﬁcantly streamlined.
Response: We agree, and in the revised paper we now streamline the discussion, eliminating
repetitions. We reduced the length of the introduction from 8 to 6 pages.
18


---

## Page 20

Figure 2: Bunching in Baseline Model with Variation in Labor Utility and Production
Technology
Figure 2 illustrates bunching in the baseline model with variations in ζ ∈{2/2.5, 2/2.8, 2/3, 2/5}. The left panel displays the allocation.
The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect utility function. The right
panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax formula. The variable on
the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
19


---

## Page 21

Figure 3: Bunching in Empirically Relevant Model with Variation in Labor Utility and
Production Technology
Figure 3 illustrates bunching in the empirically relevant model with variations in ζ ∈{2/2.5, 2/2.8, 2/3, 2/5} . The left panel displays
the allocation. The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect utility function.
The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax formula. The
variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
20


---

## Page 22

Figure 4: Bunching in Baseline Model with Variation in Project Distribution −Part I
Figure 4 illustrates bunching in the baseline model and variations with respect to ∆∈{0.00, 0.01, 0.05, 0.10}. The left panel displays
the allocation. The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect utility function.
The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax formula. The
variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
21


---

## Page 23

Figure 5: Bunching in Baseline Model with Variation in Project Distribution −Part II
Figure 5 illustrates bunching in the baseline model and variations with respect to ∆∈{0.00, 0.15, 0.20, 0.25}. The left panel displays
the allocation. The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect utility function.
The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax formula. The
variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
22


---

## Page 24

Figure 6: Bunching in Quantitative Model with Variation in Project Distribution
Figure 6 illustrates bunching in the empirically relevant economy and variations with respect to ∆∈{0.00, 0.1, 0.3, 0.5}. The left
panel displays the allocation. The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect
utility function. The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax
formula. The variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
23


---

## Page 25

Figure 7: Bunching in Baseline Model with Variation in Consumption Utility
Figure 7 illustrates bunching in the baseline model and variations with respect to γ ∈{0, 0.25, 0.5, 0.75}. The left panel displays the
allocation. The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect utility function.
The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax formula. The
variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
24


---

## Page 26

Figure 8: Bunching in Empirically Relevant Model with Variation in Consumption Utility
Figure 8 illustrates bunching in the empirically relevant model with respect to variations in γ = {0.00, 0.25, 0.50, 0.75}. The left panel
displays the allocation.
The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect
utility function. The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax
formula. The variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
25


---

## Page 27

Figure 9: Bunching with Variation in Disability with Logarithmic Consumption
Figure 9 illustrates bunching in the empirically relevant model with respect to variations in δ = {0.01, 0.05, 0.10, 0.20}. The left panel
displays the allocation.
The middle panel identiﬁes bunching by analyzing the determinant of the Hessian matrix of the indirect
utility function. The right panel identiﬁes bunching using Corollary 3 by analyzing deviations from the multidimensional optimal tax
formula. The variable on the horizontal axis is cognitive skill αc; the variable on the vertical axis is manual skill αm.
26


---

## Page 28

References
Golosov, M., and A. Tsyvinski (2006): “Designing Optimal Disability Insurance: A Case
for Asset Testing,” Journal of Political Economy, 114(2), 257–279.
Kocherlakota, N. R. (2010): The New Dynamic Public Finance. Princeton University Press.
McNeil, J. M. (1997): Americans with Disabilities: 1994-95, no. 61. U.S. Department of Com-
merce, Economics and Statistics Administration, Census Bureau.
27


---

