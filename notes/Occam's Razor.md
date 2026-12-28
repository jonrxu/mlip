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

