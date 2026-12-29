From [**A Geometric Formulation of Occam's Razor for Inference of Parametric Distributions**](https://arxiv.org/abs/adap-org/9601001?utm_source=chatgpt.com)

**Parametric distribution** - probability distribution specified by fixed, finite number of parameters, for example Gaussian distribution ($\mu$ mean and $\sigma$ standard deviation)

*Razor* - measure of complexity of a parametric distribution relative to given true distribution
- "Distance" between model family and true distribution -> Fisher Information
- MDL and Bayesian inference give empirical approximations of the razor

William of Ockham: "a plurality is never to be posited except where necessary" - i.e. you should never assume multiple causes/explanations when a simpler one suffices

Inferring parametric models usually proceeds in 2 steps: (1) parametric family chosen and (2) parameters estimated from available data
- Second task of parameter estimation is more well understood - main issue tends to be misleading local minima in the error surfaces, associated with different inference procedures
- First task of choosing model family is difficult - relies on "judicious combination of folklore, intuition, and prior knowledge"

Generally two most important techniques for model selection are **Bayesian inference** and **Minimum Description Length (MDL)**

---

## Simplicity

**What is simplicity?** Why bias our inference procedures towards simple models? What does simplicity even mean in the context of inference of parametric distributions?

Suppose given a set of $N$ outcomes $E = \{e_1 ... e_N\}$ generated i.i.d. from a true distribution $t$

Empirical distribution of events fall with high probability in some ball around $t$ in the space of distributions (in other words, they are randomly distributed around the true distribution, think in the case of linear models as $X\beta + \varepsilon$, where $\beta$ is your true parameter and $\varepsilon$ is irreducible noise)

![388](assets/Occam's%20Razor/Screenshot%202026-12-27%20at%202.49.20%20PM.png)

We want to model $t$ with one of two parametric families $M_1$ or $M_2$, where they can be modeled as manifolds embedded in space of distributions, and inference task is to pick distribution on $M_1$ or $M_2$ that describes the true distribution.

If you have infinite number of outcomes and inference time, you can use a consistent parameter estimation procedure to pick model distribution on $M_1$ or $M_2$ that gives best description of the empirical data, therefore best model of true distribution. However, we only have finite compute resources, and empirical distribution for finite $N$ only approximates true distribution, inference procedure needs to be more methodological. Preference for smaller models (less degrees of freedom) because require less computational time to manipulate, easier to optimize (fewer misleading minima in error surfaces), have less ability to fit statistical artifacts in small datasets, less prone to generalization error.

Also, if the accuracy of description of family $M$ depends on precise set of parameters, likely that true distribution will not be modeled very well by $M$ - as optimal choice of parameters will be harder to find if model is too sensitive, and also possible overfitting, meaning fitting to one sample means poorly fitting other samples. We prefer model families that describe distributions that are close to truth - more "natural" model of true distribution $t$ rather than one that just approaches $t$ at a single isolated point, see below:

![426](assets/Occam's%20Razor/Screenshot%202026-12-27%20at%203.04.05%20PM.png)

Generally, we can speak of the two properties of less degrees of freedom and naturalness as *simplicity*. This can be modeled in terms of geometry of model manifold in space of distributions - some parallel to MDL as shortest description length of data/model.

Given outcomes $E = \{e_1 ... e_N\}, e_i \in X$ draw independently from true density $t$, Bayesian approach is to compute posterior conditional probabilities $\Pr(A|E)$ and $\Pr(B|E)$, picking family with highest probability. Let $A$ be parametrized by a set of parameters $\Theta = \{\theta_1,...\theta_d\}$. Then Bayes Rule says:

$$
\Pr(A|E) = \frac {\Pr(A)}{\Pr(E)} \int d\mu(\Theta) w(\Theta) \Pr(E|\Theta)
$$

On a high level, this is asking which family of models most likely to explain observed data, while accounting for uncertainty of parameters in the family (this is where the integral appears). Here $A$ represents an entire model *family* (e.g. Gaussian distributions), $\Theta$ identifies one particular Gaussian distribution within that family. The paper is really focused on just choosing which model family is better.

## Bayes Rule

Recap of Bayes' Rule: Posterior = (Likelihood x Prior) / Evidence. Key to distinguish:
- $P(A|E)$ - how probable is model family $A$ after observing data (object of interest)
- $P(E|A)$ - how probable is observed data under this model family
- $P(A)$ - A's prior - how probable do we consider family $A$ before *any* data
- $P(E)$ - how probable is data across all possible candidate models (weighted by priors)

Entire difficulty is in this term: $P(E|A)$ - how to calculate prob of observing data given that it comes from Gaussian distribution if we don't know its params ($\mu$ and $\sigma$)

ex. say $A$ only contains 3 possible params, $P(\Theta_1) = 0.2, P(\Theta_2) = 0.5, P(\Theta_3) = 0.3$. This is the prior $P(\Theta_i | A)$. The likelihood $P(E|\Theta_i, A)$ is how likely observed dataset is for each param, for example 0.1, 0.8, and 0.2. So the overall likelihood is weighted average, which is $P(E|A)=0.48$ (law of total probability). More formally:

$$
P(E|A) = \Sigma_i P(E|\Theta_i, A)P(\Theta_i | A)
$$

This is known as marginalization, or eliminating an unknown parameter by summing over possible values. But Gaussian can have infinitely many possible values (continuous distribution) so you need an integral instead:

$$
P(E|A) = \int P(E|\Theta,A) p(\Theta|A) d\Theta
$$

In other words, what this is doing is average likelihood of observed data over every possible parameter configuration, weighted by how plausible each configuration is *before* observing data. This is also known as **marginal likelihood** or Bayesian model evidence.

Replacing this into the standard Bayes equation, we get:

$$
P(A\mid E)= \frac{P(A)}{P(E)} \underbrace{P(E\mid A)}_{\text{Marginal likelihood}}
= \frac{P(A)}{P(E)} \int p(\Theta\mid A) P(E\mid\Theta,A) \thinspace d\Theta
$$

which is equivalent to the formulation he provides above. $w(\Theta)$ in his equation represents prior density over parameters - i.e. what values of the mean and std. dev. are plausible. For example, if we were to be modeling height, a value of 170cm would be way more plausible than 500cm. More formally: $w(\Theta)=p(\Theta\mid A)$

Additionally, $d\mu(\Theta)= d\theta_1\thinspace d\theta_2\cdots d\theta_d$, or for the case of Gaussians, $d\mu(\Theta) = d\mu d\sigma$ (think we are integrating over a 2D parameter space). So the combination $w(\Theta)d\mu(\Theta)$ represents the (infinitesimal) prior probability assigned to small region of this 2D parameter space (just think the "weight" we give it).

$\Pr(E)$ represents overall evidence, for example given $A$ and $B$ are only probabilities:

$$
P(E) = P(E|A)P(A) + P(E|B)P(B)
$$

We can omit $\Pr(E)$ because we are only interested in relative comparisons between $A$ and $B$. For example, we can cancel out this factor when looking at their ratio:

$$
\frac{P(A\mid E)}{P(B\mid E)} = \frac{ \frac{P(A)}{P(E)}P(E\mid A) }{ \frac{P(B)}{P(E)}P(E\mid B) } =\frac{P(A)}{P(B)} \frac{P(E\mid A)}{P(E\mid B)}
$$

Under the paper, we also assume equal prior probabilities (unbiased as to which model family is better!) So the resulting equal prior probability is:

$$
\frac{P(A\mid E)}{P(B\mid E)} = \frac{P(E\mid A)}{P(E\mid B)}
$$

where the right-hand side is **Bayes factor** and the only thing needing comparison is $\int d\mu(\Theta) w(\Theta) \Pr(E|\Theta)$ - whichever family has greater marginal likelihood will win under equal prior assumption.

This algebraic formulation is also relevant to the paper's argument about why it is better to have simpler models. A simpler model is less likely to overfit or have certain samples fit exceptionally well - by integrating we can account for this by doing weighted average across much larger proportion of its prior parameter space -> Occam's razor!

Another connection to compression - if you have a more natural model where almost any parameter configuration works, then the parameters do not need to be specified clearly - but if only a select few work, you need far more information - if the successful region takes fraction $f$ of prior probability mass, identifying region has information cost of $I = -\log_2 f$.

## Central Limit Theorem

Now, if you repeatedly collect datasets from underlying true distribution $t$, how well would you expect model family to perform.

$$
\Pr(E\mid\Theta) = \prod_{i=1}^{N}\Pr(e_i\mid\Theta) = \exp\left[ \sum_{i=1}^{N}\ln\Pr(e_i\mid\Theta) \right]
$$

So decomposing the entire dataset $E$ into separate observations $e_1, e_2, ..., e_N$. Remember that the observations are drawn independently from same distribution. Under this assumption, we can decompose the total probability of observations given model into the product of likelihoods $\prod_{i=1}^N P(e_i | \Theta)$. We can equivalently write it in terms of exponents, so that the exponent becomes a sum over the natural log of the probabilities.

This allows us to use the Central Limit Theorem, which can be applied when you add together large numbers of independent RVs. Define the inner natural log term as $G_i(\Theta)=\ln\Pr(e_i\mid\Theta)$ (log-likelihood if 1 observation) and the outer summed term as $F(\Theta)=\sum_{i=1}^{N}G_i(\Theta)$ (log-likelihood of the whole dataset). such that $F(\Theta) = \ln P(E|\Theta)$ or alternatively $P(E| \Theta) = e^{F\Theta}$. $F(\Theta)$ is then a sum of $N$ i.i.d. RV's.

In information theory, the information content/entropy or "surprisal" of an observation is $I(x) = -\log_2 P(x)$. Here, $-G_i(\Theta)$ represents exactly the entropy for individual observations (literally the negative natural log of a probability) and $-F(\Theta)$ is the total (idealized) information cost of encoding dataset using model. So maximizing likelihood is directly equivalent to minimizing the data description length (of the model for the observed data).

Applying CLT:

$$
\Pr(F(\Theta)=f) \rightarrow \frac{1}{\sqrt{2\pi N\sigma^2}} \exp\left[ -\frac{(f-N\mu)^2}{2N\sigma^2} \right]
$$

CLT refresher: Given i.i.d. RV's $G_1, G_2, ..., G_N$, where each RV has $E[G_i] = \mu$ and $\text{Var}(G_i) = \sigma^2$, CLT says total sum approaches Gaussian $\mathcal{N}(N\mu, N\sigma^2)$. The standard deviation of this summed distribution grows proportionally to $\sqrt{N}$ not $N$.

Notably, there is no assumption that the underlying distribution is Gaussian itself! RV can follow almost any distribution - yet the sum approaches Gaussian nonetheless as number of observations grows!

Therefore, the average log-likelihood becomes more and more predictable: $\frac FN \approx \mathcal{N}(\mu, \frac{\sigma^2}N)$. As more observations collected, we get average log-likelihood around $\mu$.

## Entropy and KL divergence

Paper defines $\mu= \langle G_i(\Theta)\rangle_t = \int dx\thinspace t(x)\ln\Pr(x\mid\Theta)$ (angle brackets just denote expectation). This is saying draw observation from true distribution and evaluate how well candidate model predicts it. Here, $t(x)$ is the true underlying probability distribution that generates observations, evaluated at particular $x$ outcome (think probability density), and $P(x|\Theta)$ is the model's proposed probability density for that point.
- For example, for a series of coin flips, if we had a true distribution $t(H) = 0.6$ and $t(T) = 0.4$, and candidate model predict $q(H) = 0.7$ and $q(T) = 0.3$, then we can calculate log-likelihood per observation: $\mu = 0.6 \ln(0.7) + 0.4\ln(0.3) \approx -0.6956$. If you collect 1,000 observations, expected total log likelihood is 695.6.

Call $q(x) = P(x|\Theta)$, so $\mu = \int dx \, t(x) \ln q(x)$.
Given $\ln t(x) - \ln q(x) = \ln \frac{t(x)}{q(x)} \quad \Longrightarrow \quad \ln q(x) = \ln t(x) - \ln \frac{t(x)}{q(x)}$

We substitute in:

$$
\mu= \int t(x) \left[ \ln t(x)-\ln\frac{t(x)}{q(x)} \right]dx = \int t(x)\ln t(x)\thinspace dx - \int t(x)\ln\frac{t(x)}{q(x)}\thinspace dx
$$

The first term is just entropy $h(t)$ and the second term is KL divergence $D(t||q)$!! This gives us $\mu = -h(t) - D(t||q)$, or in paper's notation $\mu = -D(t||\Theta) - h(t)$
- Entropy represents the inherent uncertainty in a probability distribution. $H(t) = -\Sigma_x t(x) \log_2 t(x)$ - represents the minimum achievable average lossless encoding cost per observation (in asymptotic limit), assuming we know true distribution.
	- For example, a fair coin has entropy per flip of 1 bit, but an unfair coin of 99% has entropy per flip of 0.081 bits. Balasubramanian uses differential entropy $h(t)$ as it is using continuous probability density. Note $h(t)$ is *independent* of model.
- Kullback-Leibler divergence is:

$$
D_{\mathrm{KL}}(t\Vert q) = \int t(x)\ln\frac{t(x)}{q(x)}\thinspace dx
$$

This measures the difference between true distribution and candidate model - or more concretely the additional average information cost from encoding data using alternate probability distribution. KL divergence is lower-bounded by zero, and equals 0 exactly when $t=q$ (your probability distributions are equal).

For example, if actual coin has probability of heads of 0.6, and the model predicts probability of heads being 0.65, the KL divergence (in bits) is 0.0078 (meaning it costs around 0.0078 more bits for each flip), but if your model predicts probability of heads being 0.99, then the KL divergence goes up to 1.6953. In other words, the worse the candidate distribution is, the more information we are wasting when encoding observations using it.

Note that cross-entropy represents these two terms added together:

$$
\underbrace{H(p,q)}_{\text{Cross-entropy}} = \underbrace{H(p)}_{\text{Intrinsic entropy}} + \underbrace{D_{\mathrm{KL}}(p\Vert q)}_{\text{Model mismatch}}
$$

So $\mu$ is the negative of cross-entropy. While cross-entropy would measure the average cost of prediction, $\mu$ would measure the average *log likelihood* of prediction. So one way of viewing statistical modeling is trying to reduce the unnecessary information that is required to describe reality.

Taking a step back to our original formulation, since $F(\Theta)\approx N\mu$ and $\mu=-D(t\Vert\Theta)-h(t)$, then:

$$
P(E\mid\Theta) \sim e^{-N[D(t\Vert\Theta)+h(t)]}
$$

So combining this into the original $P(E|A)$ formula, we have:

$$
R_N^C(A)\propto \int d\mu(\Theta)\thinspace w(\Theta)\thinspace e^{-N[D(t\Vert\Theta)+h(t)]}
$$

Intuitively this is saying your probability of the data given the model is found by integrating over all parameters in the model family, weighing each configuration by its prior probability density, times how likely that configuration is to produce data representative of true underlying distribution (remember e^-bits approximately recovers probability).

We can separate exponential: $e^{-N[D(t\Vert\Theta)+h(t)]} = e^{-ND(t\Vert\Theta)}e^{-Nh(t)}$

Since $h(t)$ does not depend on $\Theta$, we can move outside integral:

$$
R_N^C(A)\propto e^{-Nh(t)} \int d\mu(\Theta)\thinspace w(\Theta)e^{-ND(t\Vert\Theta)}
$$

Remember that we are focused on doing comparisons between model families, so when comparing between $A$ and $B$, that constant factor doesn't change. So we get:

$$
R_N^C(A)= \int d\mu(\Theta)\thinspace w(\Theta)\thinspace e^{-ND(t\Vert\Theta)}
$$

So here we are only focused on the KL divergence term, i.e. total expected extra number of bits across all $N$ observations. As $N$ goes up, the penalty becomes harsher (as it should!) Every additional bit of encoding inefficiency *halves* the parameter setting's contribution.

Lastly, suppose you have no prior information about which parameter values are more plausible - suppose for example you use a uniform prior: $w(\Theta)=\frac{1}{\int d\mu(\Theta)}$, where denominator is the total volume of parameter space (this is a correct assumption given the fact that we are talking about naively evaluating just the model family without any parameter optimization)

Substituting this into the formula gives the candidate razor:

$$
\boxed{ R_N^C(A)= \frac{ \displaystyle\int d\mu(\Theta) \thinspace e^{-ND(t\Vert\Theta)} }{ \displaystyle\int d\mu(\Theta) } }
$$

If model perfectly matches reality, then the exponential term is exactly 1 (resultant probability is very high, just think of the original formula $P(E|A)$, probability of the data given the model being high means the model is very likely). If model does not match reality well, then divergence expands and exponential approaches 0. Razor averages these scores across the entire parameter space.. to prevent overfitting where only one ideal parameter is good enough to fit to the data. The razor is basically saying, how much of the model family's parameter space provides sufficiently accurate description of that "reality", given $N$ observations available. If family has very broad coverage across parameter space, it will receive a good score.

## Parametrization Invariance

The main limitation of this candidate razor is that we assume we naively give each param configuration an equal weight. But different param priors can give different probabilities - for example, in Cartesian uniform prior ($dx\,dy$) total area of unit circle is $\pi$ and a smaller circle of radius 0.5 has an area of $\pi/4$, so the probability of selecting a point within the smaller circle is 0.25. Now say someone else independently describe model family using $r$ and $\phi$, since $r$ is uniformly distributed between 0 and 1, $P(r<0.5) = 50\%$! Notice that simply because we parametrized *in terms of r* rather than in terms of x/y, we get different probability densities for different parts of, say, a unit sphere (in parameter space). The second parametrization assigns disproportionately more probability to regions near center of circle, by its own definition!

When you do integration with polar coordinates, the area increments are not equal, a ring near center of circle has less area than one near the outside. The area of the thin ring is about $dA = 2\pi r \, dr$, wherein the circumference increases with radius. The correct conversion between Cartesian and polar area elements is then:

$$
dx\,dy = r\,dr\,d\phi
$$

also known as the Jacobian of a coordinate transformation. The extra $r$ directly accounts for this stretching of coordinate system. So incorporating this in, you can make the polar coordinate system consistent with the Cartesian one. But why should Cartesian be the preferred one to begin with? In abstract space of probability distributions, area and volume have opaque meanings.

The previous candidate razor was not reparametrization invariant - it needs to be unchanged even when you swap out different parameters. Otherwise you can bias a model family to look arbitrarily favorable by choosing some convenient representations of parameters.

Take a more concrete example, consider family of Bernoulli distributions describing biased coins. $P(H) = \theta, P(T) = 1 - \theta$, where $0 \leq \theta \leq 1$. Consider if $\theta$ went from 0.50 to 0.51, vs. 0.98 to 0.99 - in parameter space these are exactly equal, but in the first case, the KL divergence $D_{\mathrm{KL}}(0.50\Vert0.51) \approx0.000200$ and in the second case $D_{\mathrm{KL}}(0.98\Vert0.99) \approx0.003914$. So the parameter space clearly has nonuniform statistical geometry - we need to account for this! We need a metric on parameter manifold.

**Manifold** - a space that when examined closely enough resembles ordinary Euclidean space (flat 2D surface) - statistical manifold is a space where every point represents a probability distribution
- ex. Gaussian distribution $p(x|\mu, \sigma)$ represents 2D statistical manifold because every distribution in family is specified by 2 independent parameters - when you move around this manifold, it changes the probability distribution.

![](assets/Occam's%20Razor/gaussian-manifold.png)

**Metric** - rule that determines the lengths of infinitesimal movements through a space. For example, in 2D Euclidean space, Pythagorean theorem gives us $ds^2 = dx^2 + dy^2$. In polar coordinates, the same physical distance is $ds^2 = dr^2 + r^2 d\phi^2$ (the angular change means something different depending on distance from center $r$).

A Riemannian metric more generally can be written as $ds^2 = \Sigma_{i,j} \, g_{ij}(\Theta)\,d\theta_i\,d\theta_j$ where $g_{ij}$ describes the local geometry of the space. With this metric, we can determine things like distances, angles, areas, volumes, etc. Paper is particularly interested in volume because the razor involves integrating over the entire model manifold. What is statistically meaningful equivalent of Pythagorean theorem for probability distributions??

Paper presents new improved razor:

$$
R_N(A)= \frac{ \displaystyle\int d\mu(\Theta)\thinspace \textcolor{red}{\sqrt{\det J}}\thinspace e^{-ND(t\Vert\Theta)} }{ \displaystyle\int d\mu(\Theta)\thinspace \textcolor{red}{\sqrt{\det J}} }
$$

where the only new term is $\sqrt{\det J}$, where $J$ is the Fisher information matrix. This serves the same geometric role as the extra $r$ in polar coords - corrects integration measure to account for statistical geometry of space.

## Fisher Information

Breaking down Fisher information first: for model with single parameter $\theta$:

$$
\boxed{ J(\theta)= \mathbb E_{x\sim p_\theta} \left[ \left( \frac{\partial}{\partial\theta} \ln p(x\mid\theta) \right)^2 \right] }
$$

- $\ln p(x\mid\theta)$ - measures how well the model predicts an observation on log scale
- $\frac{\partial}{\partial\theta} \ln p(x\mid\theta)$ - measures how sensitive the log likelihood of an observation is to change in the parameter $\theta$
	- This is called the **score** - if derivative is large, a small parameter change substantially affects observation's log-likelihood
- $\left( \frac{\partial}{\partial\theta} \ln p(x\mid\theta) \right)^2$ - square derivative to measure magnitude of sensitivity (irrespective of direction)
- Taking expectation to average the squared sensitivity magnitude over all possible observations generated by the model -> this result is Fisher information.

Intuitively, it measures how sensitive observable behavior of a statistical system is to changes in the underlying parameters.
- Higher Fisher info -> parameter values can be distinguished easily from observations (e.g. if you change a parameter value, how is it reflected in observations)
- Low Fisher info -> considerable changes required before resulting distributions distinguishable

For example, given simple Bernoulli distribution for flipping coin,

$$
P(H\mid\theta) = \theta, \quad P(T\mid\theta) = 1-\theta
$$

The log likelihoods are: $\ln P(H\mid\theta) = \ln \theta, \, \ln P(T\mid\theta) = \ln(1 - \theta)$

Differentiating: $\frac{\partial}{\partial\theta}\ln\theta =\frac1\theta$, $\frac{\partial}{\partial\theta}\ln(1-\theta) =-\frac1{1-\theta}$, and then squaring: $\frac1{\theta^2}$ and $\frac1{(1-\theta)^2}$

Now we have recovered the magnitude of sensitivity, and we just need to take expectation, or weighted average according to probabilities of the heads and tails:

$$
J(\theta)= \theta\frac1{\theta^2} + (1-\theta)\frac1{(1-\theta)^2}
= \frac 1 \theta + \frac 1 {1 - \theta} = \frac 1 {\theta(1-\theta)}
$$

For example, given a fair coin, the Fisher information $J(\theta)$ is exactly 4, and $\sqrt{J(\theta)}$ is 2. For a very unfair coin, e.g. probability of heads or tails being 0.99, the Fisher information is 101.01 and $\sqrt{J(\theta)}$ is 10.05 - statistical sensitivity of the parameter increases dramatically near 0 and 1.

![](assets/Occam's%20Razor/bernoulli-arcs.png)

For single parameter, Fisher information metric says $ds^2=J(\theta)d\theta^2$. Or taking square root, we get $ds = \sqrt{J(\theta)} |d\theta|$, this says how much statistical distance we travel when we change our param by a tiny amount.

For the coin example, $ds=\frac{|d\theta|}{\sqrt{\theta(1-\theta)}}$. A movement of 0.001 near $\theta = 0.5$ corresponds to about $ds = 2(0.001) = 0.002$. But same movement near $\theta=0.99$ corresponds to $ds \approx 10.05(0.001) = 0.01005$. So the second movement covers about 5x the statistical distance on the manifold - probability distribution is considerably more sensitive near $\theta=0.99$.

In multiple dims, the Fisher information becomes matrix:

$$
J_{ij}= \mathbb E\left[ \frac{\partial\ln p}{\partial\theta_i} \frac{\partial\ln p}{\partial\theta_j} \right]
$$

Since we are varying two parameters now, the resulting first-order change in the log likelihood is: $d\ln p= \frac{\partial\ln p}{\partial\theta_1}d\theta_1 + \frac{\partial\ln p}{\partial\theta_2}d\theta_2 = a\thinspace d\theta_1+b\thinspace d\theta_2$. Therefore, $(d\ln p)^2= a^2d\theta_1^2 + 2ab\thinspace d\theta_1d\theta_2 + b^2d\theta_2^2$. Taking expectation of both sides:

$$
\begin{aligned} \mathbb E[(d\ln p)^2] ={}&\mathbb E[a^2]d\theta_1^2 \cr &+2\mathbb E[ab]d\theta_1d\theta_2 \cr &+\mathbb E[b^2]d\theta_2^2 \end{aligned}
$$

More concretely, if you take the score vector (gradient of log-likelihood): $s= \begin{bmatrix} a \cr b \end{bmatrix}$
Multiplying col by row vector: $ss^T= \left[\matrix{a \cr b}\right] \left[\matrix{a&b}\right] = \left[\matrix{a^2&ab \cr ba&b^2}\right]$
Taking expectation gives Fisher information matrix $J=\mathbb E[ss^T]$
Or written out: $J=\mathbb E\left[ (\nabla_\theta\ln p) (\nabla_\theta\ln p)^T \right]$

The corresponding statistical volume element is $dv= \sqrt{\det J} \, d\theta_1  \cdots d\theta_d$, where the determinant accounts for how much the geometry stretches or contracts volume across all parameter directions.

## Jeffreys Prior

We want to set regions containing equal amounts of statistical distance should receive equal prior probability. Therefore, prior probability assigned to tiny interval should be proportional to its statistical length $p(\theta)d\theta\propto ds$. Substituting ourexpression for statistical distance:

$$
p(\theta)d\theta \propto \frac{d\theta}{\sqrt{\theta(1-\theta)}}
$$

Therefore: $p(\theta)\propto \frac{1}{\sqrt{\theta(1-\theta)}}$

So the improved  integration measure from above is equivalent to choosing particular Bayesian prior known as Jeffreys prior:

$$
w_J(\Theta)\propto\sqrt{\det J(\Theta)}
$$

For the coin example, $w_J(\theta)\propto \frac1{\sqrt{\theta(1-\theta)}}$.

Integrating the unnormalized function gets $\pi$, so with normalization we get: $w_J(\theta)= \frac1{\pi\sqrt{\theta(1-\theta)}}$. This is a Beta distribution with parameters (1/2, 1/2) - places greater probability density near zero and one

![](assets/Occam's%20Razor/Jeffreys_prior.png)

Places greater probability density near zero and one, because regions contain more statistical distance per unit of parameter change.

If we introduce an alternate coordinate $\phi = 2 \arcsin \sqrt{\theta}$, then

$$
d\phi= \frac{d\theta}{\sqrt{\theta(1-\theta)}}
$$

and the apparently complicated integration measure becomes $dV  = d\phi$.

Jeffrey's prior is actually uniform in that particular statistical-distance coordinate! Since that distribution already gives equal weight to equal amount of statistical geometry.  Note how below in terms of $\theta$ the distribution is not flat but in terms of $\phi$ the distribution is flat.

![](assets/Occam's%20Razor/Jeffreys-prior-minimal.png)

The razor looks very similar to something else in statistical mechanics called partition function - a conventional partition function takes the form: $Z=\sum_i e^{-\beta E_i}$
- Partition function is mathematical object that summarizes all possible microstates of physical system, weighted by how energetically favorable each configuration is
	- Once you know partition function as function of temperature/etc., can derive all the equilibrium thermodynamic properties of system

For a continuous space: $Z=\int e^{-\beta E(x)}\thinspace dV$

His razor is  $R_N(A)= \frac1{V_A} \int e^{-ND(t\Vert\Theta)}\thinspace dV$

The two terms are very similar. In stat mech, you are trying to assign probability to physical microstate of a system, given its energy $E$ and the temperature of the system. In stat inference, you are trying to assign a weight to each possible probability distribution within a model family, given how closely it approximates true distribution and amount of data available. Energy $E$ of microstate corresponds to KL divergence $D(t||\Theta)$, while inverse temperature $\beta$ corresponds to number of observations $N$. The Boltzmann weight $e^{-\beta E}$ takes form $e^{-ND(t\Vert\Theta)}$, and partition function, which sums the Boltzmann weights over all possible microstates, corresponds to unnormalized razor, which integrates these weights over all candidate distributions.

![](assets/Occam's%20Razor/probability-peaks-white.png)

So just like lowering temperature of physical system increasingly favors lower-energy microstates, increasing amount of available data favors distributions with lower KL divergence. In the limit of zero temperature, physical system will concentrate on the ground state, just like in limit of infinite data, statistical inference concentrates on distributions that best approximate the reality.

Suppose you have parametric model with one continuous parameter. How many bits required to specify that parameter? Answer seems to be infinite because real number can infinite many decimal places. But suppose that, given observations, two nearby values can produce statistically indistinguishable predictions. Specifying which two values is then redundant - just need to encode parameter precisely enough to identify statistically distinct distribution.
- ex. if model family contains $M$ distinguishable distributions at given resolution, identify one using fixed-length code requires $L \approx \log_2 M$. (ex. a million distinguishable distributions, you only need 20-bit fixed length cost)

## Geometry of parameter manifolds

KL divergence definition: $D_{KL}(p||q) = \int p(x) \ln \frac{p(x)}{q(x)}dx$ where $p$ is "true" distribution, and $q$ is our estimation - how much additional information needed to describe true
- Has several properties: non-negativity, if $p=q$ then the KL is zero, not symmetric! KL divergence in one direction is not the same if $p$ and $q$ are swapped

**Local geometry** - instead of comparing two whole distinct distributions, what happens to KL divergence if you just move a small distance from a particular distribution

Given model with params: $\Theta = (\theta_1, ..., \theta_d)$
Select two nearby distributions on this model manifold: $p(x)=P(x\mid\Theta_p)$, $q(x)=P(x\mid\Theta_q)$. Parameter difference becomes $\Delta\Theta=\Theta_q-\Theta_p$. Equivalently, $\Theta_q = \Theta_p + \Delta\Theta$. What happens to the KL divergence $D(\Theta_p\Vert\Theta_p+\Delta\Theta)$ when the delta value is very small? Use Taylor expansion!

**Taylor expansion review**

$$
f(x + \Delta x) \approx f(x) + f'(x)\Delta x + \frac 12 f''(x)(\Delta x)^2
$$

Zeroth order (current value) + first order (slope) + second order (curvature) + etc.

The smaller $\Delta x$ becomes, the less significant the higher order terms become, assuming sufficient smoothness. At bottom of smooth function's minimum, first derivative vanishes fully - curvature becomes leading quantity that determines how rapidly the function increases as we move away from minimum.

Consider $f(\delta) = D(p_\theta || p_{\theta+\delta})$, expand function around $\delta = 0$. Taylor expansion becomes: $f(\delta) \approx f(0) + f'(0)\delta + \frac 12 f''(0)\delta^2$. When we are at this point, both first and second terms are zero! (Zeroth order term is zero because the distributions are identical to each other, so KL divergence is just zero, and first order term is zero because of local minimum).

$$
D(p_\theta||p_{\theta+\delta}) \approx \frac 12 f''(0)\delta^2
$$

Now locally KL divergence becomes a squared distance! What is this curvature $f''(0)$?

Let's say the following is true: $D(p_\theta\Vert p_{\theta+\delta}) = \int p(x\mid\theta) \ln\frac{p(x\mid\theta)}{p(x\mid\theta+\delta)} \thinspace dx$

This is just the standard KL divergence expanded out, where our approximation $q$ is just $p_{\theta + \delta}$. Separating the logs: $D = \int p(x\mid\theta) \ln p(x\mid\theta)\,dx - \int p(x\mid\theta) \ln p(x\mid \theta + \delta)\,dx$ 

Only second integral part changes when we move around parameter space (the $\delta$ part). For convenience, let's say $\ell (x,\theta) = \ln p(x\mid\theta)$ - log likelihood of  a single observation. Expanding with Taylor's theorem:

$$
\begin{aligned} \ell(x,\theta+\delta) \approx{}& \ell(x,\theta) \cr &+\frac{\partial\ell}{\partial\theta}\delta \cr &+\frac12\frac{\partial^2\ell}{\partial\theta^2}\delta^2 \end{aligned}
$$

Substituting this into KL divergence term:

$$
D \approx \mathbb{E}_\theta [\ell(x,\theta)] - \mathbb{E}_\theta [\ell(x,\theta)] - \mathbb{E}_\theta \left[ \frac{\partial \ell}{\partial \theta} \right] \delta - \mathbb{E}_\theta \left[ \frac{\partial^2 \ell}{\partial^2 \theta} \right] \delta^2
$$

the original log-likelihood terms cancel, this gives just:

$$
D \approx - \mathbb{E}_\theta \left[ \frac{\partial \ell}{\partial \theta} \right] \delta - \mathbb{E}_\theta \left[ \frac{\partial^2 \ell}{\partial^2 \theta} \right] \delta^2
$$

With first order term disappearing, this gives expectation of second derivative of the log likelihood:

$$
D\approx -\frac12 \mathbb E_\theta\left[ \frac{\partial^2}{\partial\theta^2} \ln p(x\mid\theta) \right]\delta^2
$$

First derivative is $\frac \partial {\partial\theta} \ln p = \frac{p'}{p}$. Second derivative, using quotient rule, is: $\frac {\partial^2}{\partial\theta^2} \ln p = \frac{p''}p - \frac{(p')^2}{p^2}$

So this ultimately gives us:

$$
D\approx -\frac12\delta^2 \int p \left[ \frac{p''}{p} - \frac{(p')^2}{p^2} \right]dx
$$

Separating the terms into two integrals, we have: $D \approx -\frac 12 \delta^2 \int p'' dx + \frac 12 \delta^2 \int \frac{(p')^2}p dx$

The first term here disappears! Result of the fact that every valid probability must integrate to  $\int p(x\mid \theta)dx = 1$. Differentiate twice and you get it equals to 0. If you interchange differentiation and integration, you recover:

$$
\int \frac{\partial^2p(x\mid\theta)}{\partial\theta^2} \thinspace dx=0
$$

so first term disappears away fully.

The remaining integral can be rewritten as: $\int\frac{(p')^2}{p}\thinspace dx = \int p \left(\frac{p'}{p}\right)^2dx$, where $\frac{p'}{p} = \frac{\partial}{\partial\theta}\ln p$. Therefore, we can just insert that part into the equation, and we get:

$$
D\approx \frac12\delta^2 \int p(x\mid\theta) \left( \frac{\partial}{\partial\theta} \ln p(x\mid\theta) \right)^2dx
$$

This is exactly Fisher information!!

$$
J(\theta)= \mathbb E_\theta \left[ \left( \frac{\partial}{\partial\theta}\ln p(x\mid\theta) \right)^2 \right]
$$

Therefore, $D(p_\theta\Vert p_{\theta+\delta}) \approx \frac12J(\theta)\delta^2$. In plain English, the KL divergence for this microscopic difference is exactly a formulation of the Fisher information multiplied by the delta!

Imagine if you slightly perturb one parameter of a perfect* model. How much worse does compression become? Depends on how much you changed the parameter, how sensitive the prob distribution is to that parameter. In terms of math:

$$
D(p_\theta || p_{\theta + \delta}) \approx \frac 12 J(\theta) \delta^2
$$

Equivalently, additional information cost = constant $\times$ statistical sensitivity $\times$ squared parameter change. Fisher information is local curvature of excess information cost. (Think walking 1 meter away from bottom of a shallow vs steep valley floor).

Going back to the coin example, Fisher information of Bernoulli distribution is $J(\theta)=\frac1{\theta(1-\theta)}$. Substituting this into our derivation for $D$:

$$
D(\theta  || \theta + \delta) \approx \frac {\delta^2}{2\theta (1-\theta)}
$$

ex. fair coin where $\theta = 0.5$, $\delta = 0.01$, Fisher information is $J(0.5) = 4$. Therefore, the approximation $D(0.5||0.51)  \approx \frac 12 (4) (0.01)^2 = 0.0002$.

Exact KL divergence is: $D(0.5||0.51) = 0.5 \ln \frac{0.5}{0.51} + 0.5 \ln \frac {0.5}{0.49} \approx 0.00020004$
So just second order approximation can recover extremely accurate approximation.

ex. very biased coin $\theta = 0.9, \delta=0.01$. Fisher information is $J(0.9) = 11.111$. Approximation is $D(0.9||0.91) \approx \frac 12 (11.111) (0.01)^2 \approx 0.000556$. Exact divergence is 0.000599 so still pretty close, from just curvature estimate. Generally approximation deviates near the boundary, this is why the results describe local geometry.

Now we can generalize to many parameters, say instead of a single parameter nudge we have a vector:

$$
\Delta\Theta= \begin{pmatrix} \Delta\theta_1 \cr \Delta\theta_2 \cr \vdots \cr \Delta\theta_d \end{pmatrix}
$$

Instead of a single measure of curvature, we now have a matrix (Fisher information matrix) representing potentially different curvatures in different directions:

$$
J= \begin{pmatrix} J_{11}&J_{12}&\cdots&J_{1d} \cr J_{21}&J_{22}&\cdots&J_{2d} \cr \vdots&\vdots&\ddots&\vdots \cr J_{d1}&J_{d2}&\cdots&J_{dd} \end{pmatrix}
$$

Where each entry is represented by $J_{ij}= \mathbb E_\Theta\left[ \frac{\partial\ln p}{\partial\theta_i} \frac{\partial\ln p}{\partial\theta_j} \right]$. The multivariate result becomes, just rearranged so that it can support matrix multiplication:

$$
D(\Theta_p\Vert\Theta_q) \approx \frac12 \Delta\Theta^\top J\Delta\Theta
$$

where you still have the $\Delta\Theta$ vector being squared, but with the Fisher information matrix in the middle. In the paper, the notation is slightly different: $D(\Theta_p\Vert\Theta_q) \approx \frac12J_{ij}\Delta\theta_i\Delta\theta_j$ (a bit easier on the eyes perhaps)

**Einstein summation convention**: $\frac12 \sum_{i=1}^{d} \sum_{j=1}^{d} J_{ij}\Delta\theta_i\Delta\theta_j$ = $\frac12J_{ij}\Delta\theta_i\Delta\theta_j$
- when an index shows up twice, you just implicitly sum over its possible values

For our distance formula, we now have: $ds^2=d\Theta^\top J(\Theta)d\Theta$, which is known as the **Fisher-Rao metric**. Substituting into the KL divergence term, we have: $D_{KL} \approx \frac 12 ds^2$. For nearby distributions, equivalently, $ds \approx \sqrt{2D_{KL}}$. KL divergence is asymmetric globally but its leading local quadratic behavior is symmetric and is valid under the assumptions of paper. TLDR: locally, information loss is like squared geometric distance.

Only consider models that are $\det J \neq 0$. For example, take Gaussian whose mean is determined by $\mu = a + b$, and variance fixed. Multiple combinations of $(a,b)$ give $\mu=3$ - model effectively only has 1 degree of freedom. For unit variance, Fisher information matrix would be $J= \pmatrix{1&1 \cr 1&1}$. Determinant is therefore 0, degenerate geometry! I.e. there is a direction in parameter space along which we can move without traveling any statistical distance.

Taking the Fisher information as local metric, now we have: given Riemannian metric $g$ natural volume element $dV = \sqrt{\det g}\,d\theta_1 \cdots d\theta_d$, where $g = J$. Therefore $dV = \sqrt{\det J} \,d\mu(\Theta)$.

Substituting into the equation produces the following:

$$
\boxed{ R_N(A)= \frac{ \displaystyle\int d\mu(\Theta)\thinspace \sqrt{\det J}\thinspace e^{-ND(t\Vert\Theta)} }{ \displaystyle\int d\mu(\Theta)\thinspace \sqrt{\det J} } }
$$

where $D(t||\Theta)$ denotes how far each candidate distribution is from reality in information-theoretic terms, and $\sqrt{\det J}$ denotes how much local statistical volume each region of model occupies - both of these come from KL divergence.



