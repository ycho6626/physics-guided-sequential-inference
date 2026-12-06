# Detecting Materials by Comparing Optical Distributions

The main experiment asks whether a distribution-based method detects hazardous materials more
reliably than its component controls. It converts a spectrum into nine observed features, learns a
four-coordinate projection, scores the hazardous–benign distribution difference with optimal
transport, and filters that score over time. The original alarm workflow and a separate band-ratio
study remain available; they answer different questions.

![The main optical inference chain.](docs/figures/optical-inference.svg)

## 1. Simulate the measurement

Absorption changes the intensity of light across wavelengths, but illumination, background and
sensor noise can obscure that change. The simulator samples these factors rather than assuming a
clean material signature.

For frame $t$ and wavelength $\lambda$, the forward model has the form

$$
y_t(\lambda)=\operatorname{clip}\!\left(
G_t(\lambda)\left[I_t(\lambda)e^{-c_t L_{\mathrm{eff},t}a_t(\lambda)}
+b_t(\lambda)\right]+\xi_t(\lambda)\right).
$$

Here $y_t$ is observed intensity, $G_t$ is sensor response, $I_t$ is illumination, $c_t$ is
concentration, $L_{\mathrm{eff},t}$ is effective path length, $a_t$ is the mixture absorption
profile, $b_t$ is baseline drift and $\xi_t$ is measurement noise. Effective path length includes
humidity, distance and viewing angle. The implementation bounds optical depth before exponentiation
and clips intensity to the sensor range.

Monte Carlo sampling means drawing these quantities from specified distributions. The primary
population has constant material composition within each ten-frame sequence. The episode population
adds known onset and duration while retaining the same spectral synthesis. Simulator truth supplies
training labels and evaluation targets, not inference features.

**Contribution:** controlled observations with known hazardous or benign composition and, in the
episode experiment, known active frames.
[Implementation](modules/01_simulator/src/semgen/simulator/synthesis.py)

## 2. Preserve spectral evidence in nine channels

Eight indicators summarize signal quality and spectral shape: signal-to-noise ratio, clipping
fraction, baseline slope, baseline curvature, three band ratios and spectral entropy. A band ratio
compares mean intensity in two wavelength intervals; entropy summarizes how intensity is distributed
across the spectrum.

The ninth channel is a generalized likelihood-ratio score, called E1 in the code. It measures how much
a nonnegative combination of two target templates improves a nuisance-only fit to the raw spectrum:

$$
\ell_t=\tfrac12\left[
\min_\beta\|y_t-B\beta\|_{D^{-1}}^2
-\min_{\beta,\alpha\geq0}\|y_t-B\beta-A\alpha\|_{D^{-1}}^2
\right].
$$

$B$ contains nuisance basis vectors, $A$ contains the two synthetic target templates, $\beta$
contains unrestricted nuisance coefficients, and $\alpha$ contains nonnegative target amplitudes.
$D$ is a diagonal residual covariance estimated from training spectra. The weighted squared norm
is $\|r\|_{D^{-1}}^2=r^\top D^{-1}r$. Missing or clipped channels are excluded by the existing
scorability rules. This linear template model approximates the nonlinear simulator.

Write the combined feature vector as $v_t=(x_t,\ell_t)$, where $x_t$ contains the eight indicators.
Training features use two-fold sequence cross-fitting: each spectrum is scored with a detector fitted
without its sequence. A training mean $\mu$ and regularized covariance $\Sigma$ then give whitened
features $u_t=\Sigma^{-1/2}(v_t-\mu)$. Whitening puts correlated features on a common scale.

**Contribution:** an interpretable spectral summary plus direct template evidence before compression.
[Indicators](modules/02_indicators/src/semgen/indicators) ·
[Spectral score](experiments/src/experiment_runner/e1_target_detector.py)

## 3. Learn where hazardous and benign distributions differ

Wasserstein discriminant analysis (WDA) learns a linear projection that increases transport
dispersion between hazardous and benign examples relative to dispersion within each material class.
Optimal transport matches probability mass between two collections of examples; entropic
regularization spreads those matches rather than requiring a hard assignment.

Let $H$ and $B_0$ denote hazardous and benign training clouds. For projected clouds $X,Y$, define

$$
\begin{aligned}
\pi_\varepsilon&=\arg\min_{\pi\in\Pi}
\left[\langle\pi,C\rangle+\varepsilon\sum_{ij}\pi_{ij}\log\pi_{ij}\right],
\\
C_{ij}&=\|X_i-Y_j\|^2,
\qquad W_\varepsilon(X,Y)=\langle\pi_\varepsilon,C\rangle.
\end{aligned}
$$

$\Pi$ is the set of nonnegative match matrices with uniform row and column masses;
$i,j$ index examples and $\langle\pi,C\rangle=\sum_{ij}\pi_{ij}C_{ij}$ is total transport cost.
$\varepsilon>0$ controls entropy regularization. $W_\varepsilon$ is the transport cost under
that coupling, not the entropy-penalized objective value.

The learned matrix $P\in\mathbb R^{9\times4}$ has unit-length, mutually perpendicular columns and
maximizes the following ratio, where $I$ is the identity matrix:

$$
J(P)=
\frac{W_\varepsilon(P^\top H,P^\top B_0)}
{W_\varepsilon(P^\top H,P^\top H)+W_\varepsilon(P^\top B_0,P^\top B_0)},
\qquad P^\top P=I.
$$

Projection is applied to each example; the new coordinate is $q_t=P^\top u_t$.
The WDA implementation differentiates through a fixed number of transport updates. It selects
the training step using development sequences inside the outer training split. Regularization
scales with the median squared distance between projected hazardous and benign examples;
the final scoring stage selects its scale multiplier within training.

**Contribution:** a learned representation trained on distribution separation, not on the original
workflow's distance-derived regime labels.
[Implementation: `wda_criterion`, `fit_wda`](experiments/src/experiment_runner/operational_architecture.py)

## 4. Turn transport geometry into a score

A distance between whole distributions cannot classify a new spectrum by itself. The fitted
transport potentials extend that comparison to each projected observation.

Let $h_i,b_j$ be hazardous and benign reference coordinates, and $f_i,g_j$ their fitted transport
potentials. With $n_H,n_B$ references, the score is

$$
\begin{aligned}
\psi_H(q)&=-\varepsilon\log\!\left[\frac1{n_H}\sum_i
e^{(f_i-\|q-h_i\|^2)/\varepsilon}\right],\\
\psi_B(q)&=-\varepsilon\log\!\left[\frac1{n_B}\sum_j
e^{(g_j-\|q-b_j\|^2)/\varepsilon}\right],
\end{aligned}
$$

$$
s_t=\psi_B(q_t)-\psi_H(q_t)-\bar s.
$$

$\bar s$ is the raw score's training mean. Centering removes the arbitrary additive offset of
the potentials. The score is not itself a hazard probability; its relationship to target presence
is estimated in the next stage.

The final transport solves use damped semi-dual Newton–CG, which combines Newton updates with
conjugate-gradient linear solves. Accepted solutions meet the unchanged $10^{-6}$ marginal
residual criterion. This checks transported masses, not exact coordinate accuracy.

**Contribution:** transport changes the observation supplied to the filter.
[Coordinate](experiments/src/experiment_runner/operational_architecture.py) ·
[Solver](experiments/src/experiment_runner/operational_transport.py)

## 5. Track target presence with fixed transitions

A hidden Markov model represents an unobserved state that can change between measurements.
Here $H_t\in\{0,1\}$ means target absent or present. The probability of switching either way is
fixed at $\eta=0.05$ per frame; it is not fitted as a physical dwell-time law.

Training labels estimate score means $m_0,m_1$ and a pooled variance $\sigma^2$.
The observed clipping fraction $k_t$ inflates variance by $1+\rho k_t$, where $\rho$ is selected
inside training. The resulting frame log-likelihood ratio is

$$
e_t=\frac{(m_1-m_0)\left[s_t-(m_1+m_0)/2\right]}
{\sigma^2(1+\rho k_t)}.
$$

Let $p_t$ be the filtered probability of presence and $L_t=\log[p_t/(1-p_t)]$ its log-odds.
Starting from $p_0=1/2$, the update is

$$
p_t^-=\eta+(1-2\eta)p_{t-1},\qquad
L_t=\log\frac{p_t^-}{1-p_t^-}+e_t,\qquad
p_t=\frac1{1+e^{-L_t}}.
$$

Only one evidence channel enters the filter. Its persistence output is the expected number of
future active frames over the remaining horizon $T=10$, **including re-entry**:

$$
R_t=\sum_{j=1}^{T-t}
\left[\tfrac12+(p_t-\tfrac12)(1-2\eta)^j\right].
$$

**Contribution:** combine current spectral evidence with an explicit switching prior and forecast
future activity.
[Implementation: `fit_emission`, `filter_sequence`](experiments/src/experiment_runner/operational_architecture.py)

## 6. Convert evidence into recommendations

The final-frame log-odds $L_T$ ranks sequences for AUROC. Recommendations instead use thresholds
calibrated on the **maximum** log-odds over each benign calibration sequence, accounting for repeated
looks across frames.

For $m$ eligible benign calibration sequences and nominal rate $\alpha_0$, the threshold is the
$\lfloor(m+1)\alpha_0\rfloor$-th largest maximum. A score must exceed it strictly.
The rates are 1% for CONFIRM and 5% for RESCAN; otherwise the recommendation is HOLD.
Once confirmed, the displayed action stays CONFIRM and the first confirmation time is retained.

**Contribution:** turn scores into human-reviewed recommendations at a specified nominal
false-positive operating point.
[Implementation: `calibrate`, `policy`](experiments/src/experiment_runner/operational_architecture.py)

## 7. How the work was tested

Whole sequences are assigned to training, calibration and test before fitting. Model selection stays
inside training; calibration fixes thresholds without test labels. Comparisons use the same eligible
test sequences and paired sequence bootstrap samples, so each contrast compares matched observations.

| Arm | Change from the full method (CAND) |
|---|---|
| −OT | Without the transport score; retains WDA and uses the independent-coupling coordinate with refitted emissions. |
| −REP | Without the discriminant projection; uses all nine whitened channels with its own selected transport and emission fits. |
| −TEMP | Without Markov switching; shares CAND's fitted evidence and sets $\eta=0$, leaving likelihood accumulation. |
| S1 | Nine-channel independent-coupling coordinate with no WDA and no switching. |
| S0 | Simple sum of the per-frame E1 generalized likelihood-ratio scores. |
| D′ | Original supervised two-dimensional embedding with class-conditional HMM readouts. Primary population only. |

The episode population compares CAND, −OT, −REP, −TEMP and S0. Episode truth determines timing and
future-activity errors independently of the policy. S0 has no framewise timing or occupancy output.

The retained validation work also includes:

- **Stress tests:** flicker and degradation scenarios in the original alarm workflow, each refitted
  on its own training partition rather than tested as frozen transfer from nominal conditions.
- **Leakage controls:** held-out perturbation, label changes and row removal must leave learned
  training artifacts unchanged.
- **Numerical checks:** transport marginal residuals, gauge invariance, score dependency, projection
  gradients, serialization and unchanged frozen application.
- **Null and shortcut controls:** merged components and wrong-family pairings in the separate
  band-ratio study test whether recovery survives removal of the claimed relationship.
- **Acceptance rules:** the original workflow checks false and missed confirmations, toggles,
  calibration and minimum support. Missing denominators remain unevaluable where defined by the
  corrected evaluation, rather than becoming evidence of success.

The [results appendix](docs/OPERATIONAL_BENCHMARK.md) records the unchanged numerical findings,
uncertainty and interpretation limits. The [validation history](docs/VALIDATION.md) retains the
earlier underpowered result and leakage correction.

## 8. Other retained workflows

**Original alarm and reporting design.** Hazard-referenced Mahalanobis distances define quantile
regimes. A neural embedding learns those labels and risk scores; a four-state HMM estimates alarm
stability; deterministic persistence, hysteresis and cooldown rules produce recommendations.
Template-based detection and review reports summarize those outputs. The transport value in this
earlier design is a distribution diagnostic, not its regime-defining score. Its persistence
quantity is time to exit a confirmable state set, unlike the main method's future active-frame count.

**Separate calibrated case study.** Independent concentration variation across frames allows a
factorization to separate overlapping spectral contributions. Instrument-side calibration corrects
illumination; component selection does not use the true band ratio. The target is a band's strength
relative to another band **given that the material is present**, not presence detection.
Its [numerical result and reproduction commands](docs/CASE_STUDY.md) remain separate from the main
benchmark.

The [code map](docs/ARCHITECTURE.md) locates both workflows, their commands and their retained
implementation references.
