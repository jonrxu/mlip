Most notable work in this area being [EScAIP](https://github.com/ASK-Berkeley/EScAIP), [AllScAIP](https://people.eecs.berkeley.edu/~ericqu/allscaip/index.html), and very recently [Chi-Zero](https://ask-berkeley.github.io/chi/)

Since Chi-Zero is top of mind at the moment, I will start by looking at this paper first.

## χ₀ - Empirical Laws Guide Atomistic Modeling at Scale

Represents a significant departure from explicitly equivariant neural networks that we've seen so far in most (SOTA) MLIP architectures - the key question is whether atomistic modeling can follow same ideas as LLMs, where general architectures, big datasets, hardware-efficient computation outperform these highly specialized, handcrafted architectures (answer appears to be yes). Bitter Lesson all over again.

Trains a suite of models, ranging from 1.62B params (comparable in size to UMA large) to 74M (smallest distilled model). Biggest simulation is over 1 billion atoms. Has no explicit equivariant tensor-product layers, persistent edge representations, or exact rotational equivariance, but does incorporate spherical harmonics.

Evolution of architectures for MLIPs:

<img src="assets/Transformers/file-20261223092332211.png" width="362">

Whereas before MACE explicitly constructed representations that obey physical symmetries of atomic systems, now $\chi_0$ asks how much of that physical structure can a sufficiently large, efficiently trained Transformer learned solely from data. Feels reminiscent of the shift from CNNs to Vision Transformers - CNNs encode locality and translational equivariance directly, whereas vision transformers utilize more general computational primitives and learn the structure from the data.

Interestingly, they have a lot more depth than your traditional MLIP, which is very good (is a substitute for more complicated but fewer layers that encode physical symmetries). Teacher model has 20 transformer layers, large has 12, medium 8, and small 6. Teacher has 24 attention heads, large 16, medium and small 8. Feels just like an open source LLM rather than MLIP.

Architectural diagram overview:

<img src="assets/Transformers/file-20261223093119692.png" width="443">

This is reminiscent of Ilya Sutskever's [simulation argument](https://simons.berkeley.edu/talks/ilya-sutskever-openai-2023-08-14), which is to say it is very difficult to invent a better neural net architecture because the current architecture can already simulate this improvement. Transformer can internally implement computations performed by a new architecture. Most of the work then is just relieving bottlenecks, for example bottlenecks in the recurrent hidden state (RNN -> transformer) or across layers, etc.

## Architecture

Previously we covered that MACE encodes a radius graph and then constructs explicit edge representations, covering distance and direction, using spherical harmonics. χ₀ instead maintains a persistent representation containing only **atom tokens**. $H\in\mathbb R^{N\times d}$

What it does to compensate for this is geometry-aware attention - spatially sparse attention.

#### Initial embedding

$$
h_i^{(0)} = \mathcal N \left( \sigma \left( W_n[ \mathcal N(E_{Z_i}); \mathcal N(g_i) ] \right) \right) +D_t+c
$$

where $E_{Z_i}$ is the learned chemical embedding, $g_i$ is local geometric embedding, $D_t$ is dataset identity embedding, and $c$ is global charge/spin embedding. Element embedding is mostly consistent with MACE (just one big embedding matrix with rows for each element).

For $g_i$, they compute the zeroth and first moments of neighbor density.

$$
n_{im}= \sum_j \varepsilon\left(\frac{d_{ij}}{r_c}\right) \phi_m(d_{ij}), \quad
\mathbf m_{im}= \sum_j \varepsilon\left(\frac{d_{ij}}{r_c}\right) \phi_m(d_{ij}) \mathbf r_{ij}
$$

Here, $d_{ij}$ is the interatomic distance, $\mathbf r_{ij}$ is displacement vector, $\phi_m$ is a radial basis function, $\varepsilon$ is a smooth cutoff envelope, $r_c$ is learnable cutoff.

$\varepsilon$ takes a normalized distance $d_{ij}/r_c$ as input and returns a scalar weight (between 0 and 1). The paper uses a learnable polynomial cutoff envelope $\varepsilon(x)=(1-x^\alpha)^\beta$, where $x=\frac{d_{ij}}{r_c}$. Network learns both $\alpha$, which determines shape, and $\beta$, which determines steepness, so network can learn both how far to look and how quickly to diminish distant interactions.

<img src="assets/Transformers/file-20261223101913440.png" width="338">

So $n_{im}$ is, for a given radial basis function $\phi_m$, the summed radial basis of each neighbor of the atom, scaled by its proximity to the central atom. $\mathbf m_{im}$ is very similar, except that we now also incorporate positional information, the raw displacement vector, so that the first moment is now a vector, not a scalar, and it encodes directional information. More precisely, each neighbor within the specified $r_c$ cutoff:

$$
n_{im}= \sum_{j\in\mathcal N(i)} \varepsilon\left(\frac{d_{ij}}{r_c}\right) \phi_m(d_{ij}), \quad \text{where} \quad
\mathcal N(i)=\lbrace j\neq i:d_{ij}<r_c\rbrace
$$

The zeroth moment here feels very similar to MACE's $\ell=0$ features (incorporating only concept of distance, not direction), while first moment corresponds with $\ell = 1$ feature, with displacement magnitude absorbed into radial weighting. So this is already some simplified low-order geometric representation prior to first Transformer layer.

You can think of this like dividing the atom's vicinity into radial shells, or concentric spheres. Zeroth moment asks how much neighboring atomic density exists at this distance. First moment asks in which direction is that density mostly concentrated. So take example of the square planar vs. tetrahedron from before, the zeroth moment is identical but first moment is distinct.

<img src="assets/Transformers/file-20261223101103585.png" width="502">

Paper uses 128 radial basis functions for two spatial ranges: short range (6Å max cutoff), and long range (30Å max cutoff). (The cutoff here still seems quite a bit arbitrary lol, maybe it's based on the idea that UMA after 4 message passing layers is 6x4 = 24Å.)

So for note-taking purposes, we now have:
- Zeroth moment (each radial basis function produce one scalar summed across all neighbors):

$$
\mathbf n_i= \begin{bmatrix} n_{i1} \cr n_{i2} \cr \vdots \cr n_{iM} \end{bmatrix} \in\mathbb R^M
$$

- First moment (each radial basis function produces one 3D vector summed across all neighbors):

$$
\mathbf M_i= \begin{bmatrix} m_{i1,x}&m_{i1,y}&m_{i1,z} \cr m_{i2,x}&m_{i2,y}&m_{i2,z} \cr \vdots&\vdots&\vdots \cr m_{iM,x}&m_{iM,y}&m_{iM,z} \end{bmatrix} \in\mathbb R^{M\times3}
$$

So, given $N=1000$ atoms and $M=128$ radial basis functions, total representation is [1000, 128] and [1000, 128,  3], respectively. (Think 128 concentric shells, and an overall density as well as a geometric density).

Now, for each of these features, it is passed through another weight matrix:

$$
s_i=W_s\log(1+n_i), \quad V_i=W_vM_i, \quad \text{with} \quad W_s,W_v\in\mathbb R^{512\times128}
$$

Why the log? Because the log compresses dynamic range of neighbor density - keeps sensitivity to small values. First moment has positional information (displacement vector) so it includes negative values - which would be undefined terms in real numbers. Another way to compress vector magnitudes while preserving direction is as follows:

$$
\mathbf m'= \frac{\log(1+\Vert\mathbf m\Vert)}{\Vert\mathbf m\Vert} \mathbf m
$$

The new operations expands the representation from 128 radial basis values to 512-dim features. Then the directional features from each spatial group (remember short and long) are flattened and concatenated together into one long 4096-dim representation (512 + 1536 + 512 + 1536), before passing it through another learned two-layer MLP for the final geometric embedding.

$$
\mathbf g_i= \sigma\left( W_2\thinspace\sigma\left( W_1 \begin{bmatrix} \mathbf s_i^0 \cr \mathrm{vec}(\mathbf V_i^0) \cr \mathbf s_i^1 \cr \mathrm{vec}(\mathbf V_i^1) \end{bmatrix} +\mathbf b_1 \right)\right)
$$

where $\sigma$ is SiLU. Resulting dimension is $d$, the Transformer's hidden dimension. Varies depending on the size of the model, Teacher is 2048, large 1280, medium 1024, small 768.

This is the key architectural divergence from MACE: whereas MACE would preserve mathematical distinction between scalars, vectors, higher-order tensors, χ₀ just mashes everything together into a conventional feature vector and applies unconstrained MLP. The idea is that the transformer will take this representation and figure out how to work with it (it has the atomic structure embedded in the representation, that's all it needs).

In MACE, we had irreps - the neural net is constrained to manipulate representations according to laws of rotation and reflections. Vector feature must satisfy $h(Q\mathbf R)=Qh(\mathbf R)$, or it is considered to violate rotational equivariance. χ₀ is a bet that relaxing this constraint gives you more computational flexibility that outweighs the loss in inductive bias.

#### Geometry-aware self-attention

Ordinary Transformer attention is $\mathrm{Attention}(Q,K,V) = \mathrm{softmax} \left( \frac{QK^\top}{\sqrt{d_k}} \right)V$

Really most of the work being done is just the $QK^\top$ term, i.e. finding the relationships between pairs of tokens (or atoms). χ₀ instead uses:

$$
\mathrm{softmax} \left[ QK^\top+B(\mathbf r/r_c,A) \right]V
$$

queries and keys also receive per-head RMS normalization, so that attention focuses on how well key/query match, not taking into account raw magnitudes.

$$
\mathrm{RMSNorm}(x)= \gamma\odot\frac{x}{\sqrt{\mathrm{mean}(x^2)+\epsilon}}
$$

where $\gamma$ is learnable scaling weights and $\epsilon$ is tiny constant to prevent div. by 0

The additional $B$ term in the softmax equation is a geometry-dependent attention bias, rewarding **proximity** and **interaction**. For non-periodic system, equations can be simplified to:

$$
B_{ij}=R_{ij}+C_{ij}
$$

So attention score can be decomposed to feature similarity $q_i^\top k_j$, distance/locality $R_{ij}$, and directional interaction $C_{ij}$.

First term is **standard self-attention**, where you have your query and key weight matrices $W_Q, W_K$ and you compute your queries and keys for each atom like so $q_i=W_Qh_i$, $k_j=W_Kh_j$ before computing dot product $s_{ij}^{\text{content}}=q_i^\top k_j$. This is χ₀ form of message passing - instead of doing direct message passing among atoms in the vicinity, just do standard attention with dot products between pairwise atom representations, taking into account the representation already contains information like location and identity and such (although simplified).

But we also need to correct for an **explicit spatial locality bias**, because the representation alone is probably not sufficient. So the second term adds in:

$$
R_{ij}= m\left[ 1-\varepsilon\left(\frac{d_{ij}}{r_c}\right) \right]
$$

where $\varepsilon(x)=(1-x^\alpha)^\beta$ and $m=-23$ arbitrarily by the paper. Same kind of cutoff formula as before. Intuitively, at very small distances, $d_{ij}$ is very small, so $\varepsilon(0)=1$, therefore $R_{ij}=0$. Near cutoff, $\varepsilon(1)=0$, so $R_{ij}=-23$. After exponentiation in softmax, $e^{-23}\approx10^{-10}$, so the interaction is extremely suppressed (basically zero). This highly rewards elements that are close by and penalizes atoms that approach or beyond cutoff.

Implementation also includes an additional tapering function $t(d_{ij})$ that multiplies two of the terms: $s_{ij}= \underbrace{t(d_{ij})q_i^\top k_j}_ {\text{Tapered content}} + R_{ij} + \underbrace{t(d_{ij})C_{ij}}_ {\text{Tapered gate}}$. The taper activates during final 0.5Å, such that the contribution goes to zero quickly, and at the cutoff it is exactly zero. This ensures that learned content and geometric interactions fade smoothly as atoms leave neighborhood - this makes sense, most attention scores must be zero or you would have way too much influence of other atoms on any given atom. Paper also smoothly clamps both terms to [-10, 10].

The third term is **radial-angular gate**.

$$
C_{ij}= \sum_{\rho,\alpha} u_i^{\rho\alpha} w_j^{\rho\alpha} \phi_\rho(d_{ij}) Y_\alpha(\hat{\mathbf r}_{ij}), \qquad u_i=W_uh_i,\quad w_j=W_wh_j
$$

Just an observation, this is why the per-atom embedding is so important and central to the paper, because all these attention-based mechanisms require comparing between *atoms*, not edges. So if your atom embedding is not good enough, then you won't be able to do all these advanced functions to determine things like radial information. Another way of saying this is that doing attention over atoms may be more efficient than an edge-based computation method. The exception to this rule is the second term, which includes explicit edge distances between pairs of atoms, and part of the third term.

Authors expand displacement using four Gaussian radial basis functions, and real harmonic features through degree $\ell=3$. Since $(3+1)^2 = 16$ harmonic features for $\ell=3$, then there are 4x16 = 64 geometric basis functions per short-range attention head.

<img src="assets/Transformers/file-20261223114612684.png" width="499">

Why do we need more radial basis functions when we already had 128 from before? The original 128 corresponded to *per-atom* embeddings, we summed over all the neighbors and encoded each distance using 128 functions before aggregating. The resulting embedding describes overall radial distribution surrounding the atom, but not the explicit per-neighbor distance information. So one way of saying it is that it describes how "busy" the atom's immediate environment is.

Now we have a different problem focused on attention, or specific atom-to-atom interactions. Need to figure out information about the specific pair, so the overall "busyness" of each atom is not informative enough (ex. a very busy atom can be compared with a single neighbor atom of interest).

More precisely, the formula can be written as:

$$
C_{ij}= \sum_{\rho=1}^{4} \sum_{\alpha=1}^{16} u_i^{\rho\alpha} w_j^{\rho\alpha} \phi_\rho(d_{ij}) Y_\alpha(\hat{\mathbf r}_{ij})
$$

where $\rho$ indexes the 4 Gaussian radial basis functions, $\alpha$ indexes 16 spherical harmonic components up to $\ell=3$. Importantly, $\alpha$ corresponds to the spherical harmonic component, not angular degrees, so $Y_\alpha$ outputs a scalar, not a vector as before with $\mathbf Y(\hat{\mathbf r}_ {ij})$.

$u_i$ and $w_j$ are learned 64-dim linear projections of the 4096-dim atom embeddings, but reshaped into a 4x16 matrix as shown:

$$
\underbrace{W_u}_{64\times2048} \underbrace{h_i}_{2048\times1} = \underbrace{u_i}_{64\times1} = \begin{bmatrix} 0.21&0.53&0.17&\cdots&0.82 \cr 0.34&0.12&0.61&\cdots&0.45 \cr 0.71&0.44&0.29&\cdots&0.13 \cr 0.18&0.93&0.56&\cdots&0.72 \end{bmatrix}
$$

Each entry now corresponds to a particular radial-angular basis combination ($\rho$, $\alpha$). So one intuitive way of viewing the dimensions is to first construct geometric features using an outer product between the radial basis functions and spherical harmonics, as follows:

$$
G_{ij}= \underbrace{\boldsymbol\phi(d_{ij})}_{4\times1} \underbrace{\mathbf Y(\hat{\mathbf r}_{ij})^\top}_{1\times16}, \qquad G_{ij}\in\mathbb R^{4\times16}
$$

Then perform element-wise multiplication and sum everything. `C_ij = (u_i * w_j * G).sum()`

Conceptually, it still feels like attention, because you are still kind of taking the dot product of a query and key vector (it's from different learned weight matrices but the underlying idea is the same), but now you are incorporating in additional terms that weights the distance and incorporates spherical harmonic components representing direction.

Standard attention content score: $s_{ij}=\sum_{d=1}^{128}q_{id}k_{jd}$

Geometric attention gate: $C_{ij}= \sum_{d=1}^{64} u_{id}w_{jd} \underbrace{G_{ij,d}}_ {\text{Geometric weight}}$

If you compare the overall equation for the radial angular gate with the equation from MACE, they look remarkably similar (both incorporating distance via radial basis functions and direction via spherical harmonics):

$$
A_{ik\ell m} = \sum_j R_{k\ell}(r_{ij}) Y_\ell^m(\hat{\mathbf r}_{ij}) W_{kz_j},
\qquad C_{ij} = \sum_{\rho,\alpha} u_i^{\rho\alpha} w_j^{\rho\alpha} \phi_\rho(r_{ij}) Y_\alpha(\hat{\mathbf r}_{ij})
$$

To summarize the 3 forms of attention being used:
- Content-based attention - uses learned atom representations detailing chemical & environmental characteristics and standard 128-dim attention to ask *how relevant* are two atoms
- Radial cutoff bias - explicitly uses interatomic distance to enforce spatial locality and ask whether atoms are close enough for their interactions to matter (does not incorporate LR electrostatics)
- Radial-angular geometric gate - uses separate learned projections + 4 new Gaussian radial basis functions + 16 angular copmonents, to perform weighted 64-dim dot product - applies only to short range attention heads - given identities and environments of atoms, does relative distance and orientation favor interaction?

These 3 scalars are then combined before applying softmax, and then deriving the new atom embedding: $a_{ij}=\mathrm{softmax}_ j(s_{ij})$, $h_i'=\sum_j a_{ij}v_j$

Quite elegant in my view. Much cleaner than the messiness of explicit equivariance.

#### Directional values

Conventional attention layer will compute $o_i=\sum_j a_{ij}v_j$ with $a_{ij}$ as attention weight.

Even if attention weights do capture geometric information, the value vectors may not actually transfer the relative directional information (since attention only acts as a scalar weight). Therefore, we can augment short-range attention head with an additional geometric moment

$$
\mathbf d_i=\sum_j a_{ij}p(\mathbf r_{ij})
$$

where $p$ contains all 19 Cartesian monomials of deg. 1 thru 3.

ex. degree 1 components $[x,y,z]$, degree 2 components: $[x^2,y^2,z^2,xy,xz,yz]$, degree 3 components: $[x^3,y^3,z^3,x^2y,x^2z,xy^2,y^2z,xz^2,yz^2,xyz]$

Can think of it as roughly direction (1st moment), shape (2nd moment), and then higher-order

Final attention output is $o_i= \sum_j a_{ij}v_j + W_d\sum_j a_{ij}p(\mathbf r_{ij})$. The attention weights are now explicitly contributing distance information, such that the neural net can distinguish these two environments. Higher-degree monomials allow it to capture more complicated geometric arrangements, including cases where the first-degree contributions cancel.

My question: why not do a weighted sum of value vectors multiplied by displacement polynomial features? That is to say, why are these separate terms rather than weighted term of the value vector? Because $W_d$ is linear, it can be rewritten as: $h_i'=\sum_j a_{ij} \left[v_j+W_d\mathbf p(\mathbf r_{ij})\right]$, so each message has two additive contributions (learned representation of neighbor atom + explicit geometric representation to atom). My take: $h_i'=\sum_j a_{ij} \left[v_j\odot W_d\mathbf p(\mathbf r_{ij})\right]$ - geometry directly modulates information transmitted by each neighboring atom. This preserves some information like which atom is located in which direction. One argument against this is just computational efficiency:

$$
W_d\sum_j a_{ij}\mathbf p(\mathbf r_{ij})
$$

Here you only apply the learned projection once per *atom*, i.e. after having summed over all geometric features. Now under multiplicative approach, we instead need to multiply the learned projection per *edge*, since each neighboring atom has a different value vector $v_j$:

$$
\sum_j a_{ij} \left[v_j\odot W_d\mathbf p(\mathbf r_{ij})\right]
$$

So roughly 50x more projection computation, assuming each atom has around 50 neighbors. So while χ₀ uses multiplicative chemistry-geometry coupling in attention score (mapping the relationships between atoms), does not use it in value pathway (might arguably be more important? but who knows..)

#### Learning locality

Divide attention heads in every layer into 2 groups:
- Short range - 12 head count (teacher) with max cutoff 6Å
- LR - 12 head count, with max cutoff 30Å for non-periodic systems

Each group within each layer has its own learnable cutoff and envelope parameters, all cutoffs initialized at 5Å. After training, different layers can specialize with different spatial receptive fields (similar to how MoE works in general with LLMs!) - learned cutoff radius does not consistently increase as network depth increases. Some early layer can specialize in LR communication, later layers go back to local interactions.

![](assets/Transformers/Screenshot%202026-12-23%20at%201.28.39%20PM.png)

Highlighted (in black circles) shown below with different cutoffs. **Note**: all 12 heads within each group share the same learnable cutoff envelope $(r_c,\alpha,\beta)$!!

![](assets/Transformers/Screenshot%202026-12-23%20at%201.29.03%20PM.png)

Previous work with AllScAIP used two separate attention stages, first local neighborhood attention for a given atom, and then global all-to-all attention (expensive step, scales $N^2$ as $N$ grows). χ₀ applies attention across both spatial ranges, not exactly global, but one that is short range and one that is longer range, and then concatenates these together before moving on further through the neural net.

Cutoffs are learned per layer/head group during training - but then frozen during conservative fine-tuning. The attention weights are input dependent but the receptive field stays fixed and doesn't dynamically change for different atoms (room for optimizations like what BranchIP was doing).

Would be cool to do some further interpretability work on this neural network!

#### Physical properties
Still preserves certain physical inductive biases:
- Translation invariance (use relative displacement vectors): $\mathbf r_{ij}=\mathbf r_j-\mathbf r_i$
- Permutation symmetry - no sequential ordering to atoms (atom vectors might as well be random)
- Energy extensivity - atom energy contributions summed $E=\sum_i E_i$ (apply energy normalization transformations before summation to preserve this)
- Energy conserving forces $\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}$
- Smooth interactions - cutoff envelopes smoothly suppress interactions near spatial boundary
- Periodic boundary conditions - incorporate periodic lattice images into geometric attention bias using log-sum-exp aggregation: $B_{ij} = \log\sum_L \exp(R_{ijL}+C_{ijL})$
	- Periodic lattice images - virtual copies of atoms for simulating infinitely repeating material - means an atom and its copy can both be in another atom's cutoff radius
	- Therefore each image has its own geometric bias $R_{ijL} + C_{ijL}$, where $L$ indexes periodic lattice translations
	- All periodic images should add together in attention-weight space

Non-periodic system: $s_{ij}=q_i^\top k_j+R_{ij}+C_{ij}$

Periodic system: $s_{ij}=q_i^\top k_j+ \log\sum_L\exp(R_{ijL}+C_{ijL})$

$$
e^{s_{ij}} = \underbrace{e^{q_i^\top k_j}}_{\text{Shared content}} \underbrace{\sum_L e^{R_{ijL}+C_{ijL}}}_{\text{Multiple geometric contributions}}
$$

Perhaps another reason why it is more efficient to do additive contributions vs multiplicative

What about rotational equivariance? It is learned approximately. In training, every atomic config does a uniformly random 3D rotation - all the coordinates, forces, stresses, etc., rotated consistently. So across its training run, model will see different orientations and learn to ignore it when predicting energy.

<img src="assets/Transformers/Screenshot%202026-12-23%20at%201.47.00%20PM.png" width="427">

Cosine similarity between aligned forces produced from rotated configurations - as training increases, get better consistency (smaller models have better rotational consistency!! since exposed to more training examples - for same compute)

## Training

#### Direct force prediction
First train directly on energies, forces, stresses

Neural network directly outputs forces on each atom: $\hat{\mathbf F}=f_\theta(\mathbf R,\mathbf Z)$

From there, calculate loss against ground truth forces: $\mathcal L=\Vert\hat{\mathbf F}-\mathbf F_{\mathrm{true}}\Vert^2$

Then backprop to update model params accordingly (standard stuff): $\frac{\partial\mathcal L}{\partial\theta}$

#### Conservative fine-tuning

Forces are negative gradient of energy w.r.t atom positions: $\hat{\mathbf F}=-\frac{\partial E_\theta}{\partial\mathbf R}$

So force loss can be written as: $\mathcal L= \left\Vert -\frac{\partial E_\theta}{\partial\mathbf R} -\mathbf F_{\mathrm{true}} \right\Vert^2$

But need to differentiate this loss w.r.t. model params, so it becomes a 2nd derivative:

$$
\frac{\partial}{\partial\theta} \left(\frac{\partial E_\theta}{\partial\mathbf R}\right) = \frac{\partial^2 E_\theta} {\partial\theta\thinspace\partial\mathbf R}
$$

This means that direct force training has a significant advantage in computational cost and memory requirements, at the cost of conservative forces. So it makes sense to first learn through direct force pretraining to understand useful atomic representations cheaply, before doing "conservative fine-tuning" where you derive forces from energy to correct/enforce physical consistency. Interestingly it is this second part that although has much less training data that still uses up most of the compute (~8000 vs ~7000 GPU-hours)

#### Training dataset

CommonChem - combined dataset of 543 million atomic structures and 37 billion atoms across 9 datasets:
- OMol25 - biomolecules, electrolytes, metal complexes, organic molecules, reactions
- OPoly26 - charged polymers, fragmented structures, reactive configurations
- OMat24 - crystals, ab initio molecular dynamics, perturbed structures
- sAlex25, OC20, OC22, OC25, ODAC25, OMC25

Training data distribution - do not sample proportionally to dataset size! Optimize sampling distribution according to difficulty of each chemical domain, as follows:
- 50.8% molecules, 24.4% catalysts, 9.8% polymers, 7.8% inorganic materials, 4.7% molecular crystals, 2.5% metal-organic frameworks

They train preliminary model for 100k steps, then fit power laws to each subset's training error, and from there estimate how many steps each chemistry requires to get to target accuracy (can you extrapolate that much with only 100k steps?)

- more difficult chemistries have higher sampling weights. highly correlated datasets are discounted

Discard training structures containing more than 350 atoms - but can demonstrate inference on a system of >1 billion atoms using student model (see below)

Training objective is a weighted mixture of different learning problems:

$$
\mathcal L(\theta)= \sum_{d=1}^{D} p_d\thinspace \mathbb E_{x\sim\mathcal D_d} [\mathcal L_d(\theta;x)]
$$

where $p_d$ is the sampling probability of each domain. So the optimization objective is heavily determined by the data mixture. Improving/optimizing one domain (electrolytes) can come at expense of biomolecular accuracy if the model is not expressive enough (negative transfer). One particular thing to worry about is coverage, as small peptides/proteins are above the 350 atom cutoff.

Different datasets use different density functionals, assigning different energies to identical atomic configurations. So to account for this, paper uses a shared Transformer backbone with separate pretrained output heads - covering ωB97M-V (molecules/polymers), PBE (materials/crystals), RPBE (catalysts)
- Other details including dataset-specific embeddings, reference energies, normalization constants, etc.

Paper also claims it evaluates χ₀ against coupled-cluster benchmarks to see if generalizes beyond level of theory of training data (DFT). Generally performs better than UMA-S and comparable models. Can a neural network theoretically outperform its training labels?

In theory doesn't seem so:

$$
E_{\mathrm{ML}}-E_{\mathrm{CC}} = \underbrace{E_{\mathrm{ML}}-E_{\mathrm{DFT}}}_{\text{ML approximation error}} + \underbrace{E_{\mathrm{DFT}}-E_{\mathrm{CC}}}_{\text{DFT approximation error}}
$$

Some caveats:
- error cancellation - MLIP is not as good at approximating DFT but actually closer to CC by virtue of that.
- Denoising - suppose labels generated through $y_{\mathrm{DFT}}(x)=f(x)+\epsilon(x)$. Neural net trained across sufficiently diverse data may learn smoother approximation, model could recover underlying signal more accurately than individual noisy calculation. However, primary errors of DFT functionals often systematic and chemistry-dependent.
- If the model is trained across multiple levels of theory, which might improve generalization broadly speaking

**Δ-learning** - if you have large DFT dataset and much smaller coupled-cluster dataset, you can first train a foundation model on DFT: $E_{\mathrm{base}}(x)\approx E_{\mathrm{DFT}}(x)$

Then calculate difference between coupled-cluster and DFT energies for smaller subset: $\Delta E(x)=E_{\mathrm{CCSD(T)}}(x)-E_{\mathrm{DFT}}(x)$

Train a second model to approximate this correction (if systemic): $\Delta E_\phi(x)\approx\Delta E(x)$

Then you can do predictions as follows: $E_{\mathrm{final}}(x) = E_{\mathrm{base}}(x)+\Delta E_\phi(x)$

Past work includes [ANI-1ccx](https://www.nature.com/articles/s41467-019-10827-4) (Nature Commun, 2019).

In this case it just seems that the model is very good at approximating the underlying high-quality functional, which generally will bring it closer to coupled-cluster level accuracy.

> "Perhaps even more interestingly, when we investigated some of the model’s apparent errors, we found that it had actually discovered lower-energy structures than those in the reference data, which we subsequently verified with DFT calculations." from [Twitter](https://x.com/YutongBAI1002/status/2135861714059149789)

Referring to 3 OMol25 benchmark tasks - ligand strain, conformer optimization, protonation - model found a lower-energy local minimum than in the reference dataset, and running DFT confirmed it - account for 70% of apparent model errors on these relaxation tasks

Shows MLIP can provide a smoother approximation of potential energy surface that changes which minima are accessible during optimization - model can surpass the underlying dataset in its coverage of the configuration space (but not necessarily the accuracy of the theory).

#### Scaling laws

Paper also includes Chinchilla-style scaling experiments - given fixed computational budget should you train larger model on fewer atoms, or smaller model on more atoms? vis a vis the graph above showing multiple lines in increasingly darker gradient

Paper approximates direct pretraining compute: $C\approx6ND$, where $N$ is # of active model params and $D$ is number of atoms processed during training

For gradient-based conservative training, estimate $C\approx12ND$ (this intuitively makes sense, doing same number of params + data cost twice as much for conservative training)

![](assets/Transformers/Screenshot%202026-12-23%20at%202.03.25%20PM.png)

Sweep from 72 million to 3.3 billion params - at target pretraining budget, fitted optimal model size depends on chemistry (molecules / all data / periodic systems). Ultimately chose a 1.62B param teacher.

Also for training data, some molecular subsets require 10x as many training steps as bulk crystal subsets to achieve targeted error - training data diversity (!) more important than just pure quantity. Data-mixture science is just as important in MLIPs as in LLMs (obviously!)

#### Computational efficiency

Existing equivariant graph architectures do not run efficiently on GPU hardware, which is well suited for dense matrix multiplication and not good for graphs, irregular memory access, etc.

<img src="assets/Transformers/Screenshot%202026-12-23%20at%202.07.03%20PM.png" width="346">

Hardware utilization (Model FLOPs Utilization or MFU) is **much** higher on B300 hardware vs. UMA/Nitro -> authors claim up to 50x hardware utilization improvement - this is really good!!

Model optimized for mostly dense Transformer operations - geometry specific computations done with fused GPU kernels - more to read on this!!

Also found a way to decompose FP32 activations into 3 BF16 components: $x\approx x_h+x_l+x_u$. Idea is that if you do multiple BF16 tensor-core computations, it can be a proxy for 1 FP32 calculation: $Wx\approx Wx_h+Wx_l+Wx_u$. Similar story for attention dot products. Allows for high throughput tensor cores to be used while recovering ~FP32 force accuracy.

Architecture + GPU implementation co-design!

For overcoming the limitation of exploding quadratic complexity, they do optimizations on attention. Small systems get dense all-pairs attention, large systems get spatially blocked sparse attention $O(N)$ at fixed density and cutoff, and for very large systems, spatial domain decomposition across multiple GPUs. Since the attention strictly goes to 0 beyond learned cutoff, computation can be artificially restricted to spatial region - and atoms far enough apart don't need direct attention-score evaluation. So this approximately can recover linear scaling - assuming fixed interaction range, bounded local density. Remaining question, how to handle LR effects? Is this implicitly encoded in the neural net? Seems like it would be, but is it effective? Water density seems to be OK.

I'm wondering based on the work of BranchIP and others if this can be improved further or learned automatically, like dynamic attention or selective attention combined with some recurrent state, similar to the work done by Cartesia AI (see recent paper [Ark](https://arxiv.org/abs/2612.06276v1)).

For the billion atom simulation, they needed 72 GB300s or a full NVL72 rack, running 14 million atoms per GPU (crazy...), using their water-specialized small χ₀, trained with on-policy distillation where student generates water and teacher can label it (many of the most important ideas in LLMs carry over well to this! surprising and satisfying!)

![](assets/Transformers/Screenshot%202026-12-23%20at%202.24.16%20PM.png)

Still remaining challenge is whether temporal efficiency is good enough or not. This is arguably the main problem that algorithms + architecture should attack.

In particular, the main (algorithmic) bottleneck seems to be $O(Nd^2L)$, where $N$ is # of atoms, $d$ is hidden dimension, and $L$ is # of layers (this is accounting for removing most pairwise attention costs). For large hidden dimensions, this can still blow up for very large sims. Now the question is whether you need all 1 million tokens or can you drastically simplify them. Developing a multi-scale architecture seems top priority.
