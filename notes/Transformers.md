Most notable work in this area being [EScAIP](https://github.com/ASK-Berkeley/EScAIP), [AllScAIP](https://people.eecs.berkeley.edu/~ericqu/allscaip/index.html), and very recently [Chi-Zero](https://ask-berkeley.github.io/chi/)

Since Chi-Zero is top of mind at the moment, I will start by looking at this paper first.

## χ₀ - Empirical Laws Guide Atomistic Modeling at Scale

Represents a significant departure from explicitly equivariant neural networks that we've seen so far in most (SOTA) MLIP architectures - the key question is whether atomistic modeling can follow same ideas as LLMs, where general architectures, big datasets, hardware-efficient computation outperform these highly specialized, handcrafted architectures (answer appears to be yes). Bitter Lesson all over again.

Trains a suite of models, ranging from 1.62B params (comparable in size to UMA large) to 74M (smallest distilled model). Biggest simulation is over 1 billion atoms. Has no explicit equivariant tensor-product layers, persistent edge representations, or exact rotational equivariance, but does incorporate spherical harmonics.

Evolution of architectures for MLIPs:

![362](assets/Transformers/file-20261223092332211.png)
Whereas before MACE explicitly constructed representations that obey physical symmetries of atomic systems, now $\chi_0$ asks how much of that physical structure can a sufficiently large, efficiently trained Transformer learned solely from data. Feels reminiscent of the shift from CNNs to Vision Transformers - CNNs encode locality and translational equivariance directly, whereas vision transformers utilize more general computational primitives and learn the structure from the data.

Interestingly, they have a lot more depth than your traditional MLIP, which is very good (is a substitute for more complicated but fewer layers that encode physical symmetries). Teacher model has 20 transformer layers, large has 12, medium 8, and small 6. Teacher has 24 attention heads, large 16, medium and small 8. Feels just like an open source LLM rather than MLIP.

Architectural diagram overview:

![443](assets/Transformers/file-20261223093119692.png)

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

![338](assets/Transformers/file-20261223101913440.png)

So $n_{im}$ is, for a given radial basis function $\phi_m$, the summed radial basis of each neighbor of the atom, scaled by its proximity to the central atom. $\mathbf m_{im}$ is very similar, except that we now also incorporate positional information, the raw displacement vector, so that the first moment is now a vector, not a scalar, and it encodes directional information. More precisely, each neighbor within the specified $r_c$ cutoff:

$$
n_{im}= \sum_{j\in\mathcal N(i)} \varepsilon\left(\frac{d_{ij}}{r_c}\right) \phi_m(d_{ij}), \quad \text{where} \quad
\mathcal N(i)=\lbrace j\neq i:d_{ij}<r_c\rbrace
$$

The zeroth moment here feels very similar to MACE's $\ell=0$ features (incorporating only concept of distance, not direction), while first moment corresponds with $\ell = 1$ feature, with displacement magnitude absorbed into radial weighting. So this is already some simplified low-order geometric representation prior to first Transformer layer.

You can think of this like dividing the atom's vicinity into radial shells, or concentric spheres. Zeroth moment asks how much neighboring atomic density exists at this distance. First moment asks in which direction is that density mostly concentrated. So take example of the square planar vs. tetrahedron from before, the zeroth moment is identical but first moment is distinct.

![502](assets/Transformers/file-20261223101103585.png)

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