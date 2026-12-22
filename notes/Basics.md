## Physical symmetries

**Translation invariance** - moving molecule 10Å to right should have no effect on internal energy.

$$
E(\mathbf R+\mathbf t)=E(\mathbf R)
$$

**Rotation invariance** - rotating entire molecule should also preserve energy.

$$
E(Q\mathbf R)=E(\mathbf R)
$$

**Permutation invariance** -  changing order of atoms in input array should have no effect on prediction.

**Rotation equivariance** - when rotating molecule, the forces should rotate correspondingly:

$$
\mathbf F(Q\mathbf R)=Q\mathbf F(\mathbf R)
$$

"equivariance" - transforms predictably

**Energy extensivity** - have 1 water molecule with energy  $E$. If you put two water molecules far apart, total energy should be $2E$. Solution: decompose total energy into contributions from individual atoms.

$$
E=\sum_{i=1}^{N}E_i
$$

Each atom's contribution depends on its surrounding chemical environment.

## Graph Neural Networks

Represent atomic system as a graph, where nodes represent atoms, edges represent neighboring atomic pairs, node features represent chemical information, edge features represent geometric information. Edges ~ spatial proximity.

Construct radius graph: $\mathcal N_i=\lbrace j:\Vert \mathbf r_i-\mathbf r_j\Vert \lt r_c \rbrace$, where $r_c$ is the cutoff radius. Graph can change dynamically as atoms move around. But all atoms nearby are included so as to be able to model chemical reactions, bond breaking, & diffusion, without needing fixed molecular topology.

Implications for scaling: fully connected network scales $O(N^2)$ with the number of atoms, whereas this radius graph scales only $O(Nk)$. $k$ can stay relatively constant as system grows -> now we have linear scaling!

**Atomic embeddings**
- Vocabulary - chemical elements (as opposed to word vocabulary)
	- Generate an embedding ``h=embedding(Z)``
	- Can encode elemental information now
- Geometric embeddings - for every directed $i \rightarrow j$, calculate relative displacement vector $\mathbf r_{ij}=\mathbf r_j-\mathbf r_i$, distance magnitude $r_{ij}=\Vert \mathbf r_{ij}\Vert$, direction $\frac{\mathbf r_{ij}}{r_{ij}}=\hat{\mathbf r}_{ij}$ (divide displacement vector by magnitude, basically get unit vector)

**Radial basis functions** - instead of giving single distance value, expand into vector of basis functions
ex. Gaussian radial basis functions: $\phi_k(r)=\exp[-\gamma(r-\mu_k)^2]$

![421](assets/Basics/file-20261221160601350.png)

For example, a distance of 2.1Å can be represented with large activation near 2Å and smaller activations nearby. Scalar distance -> 32-dim geometric embedding.

**Smooth cutoff envelopes** - if atom goes slightly outside hard cutoff region, predicted energy could swing unreliably. Instead, multiply messages by smooth function that approaches 0 as distance reaches cutoff.
ex. cosine envelope

$$
f_c(r)= \begin{cases} \frac12\left[\cos\left(\frac{\pi r}{r_c}\right)+1\right] & r \lt r_c \cr 0 & r\geq r_c \end{cases}
$$

![433](assets/Basics/file-20261221161022524.png)

## Message passing

Passing information between the atom embeddings to give each atom information about its neighbors, with message-passing neural network.

Construct messages: $m_{ij}^{(l)} = \phi_\theta \left(h_i^{(l)},h_j^{(l)},e_{ij}\right)$ (current atom, neighbor atom, edge relationship)

Then sum messages (result independent of neighbor ordering):

$$
m_i^{(l)}=\sum_{j\in\mathcal N_i}m_{ij}^{(l)}
$$

Update atomic representations: $h_i^{(l+1)} = h_i^{(l)}+ \psi_\theta(h_i^{(l)},m_i^{(l)})$ (including that residual connection)

With multiple layers of message passing, atom can incorporate information from many distant parts of the graph.

## Limitations

Even with the exact same representations, some other things can vary such as the angle between atoms (e.g. hydrogens in a water molecule). From perspective of oxygen atom, the incoming radial information is identical for hydrogen atoms that are close together vs further apart from each other, but this discrepancy affects energy.

![144](assets/Basics/Screenshot%202026-12-21%20at%204.20.25%20PM.png)

Solution: introduce directional features. Let $u$ and $v$ be unit vectors pointing from oxygen to hydrogens.

$$
\mathbf s=\mathbf u+\mathbf v
$$

$$
\begin{aligned} \Vert \mathbf s\Vert^2 &=(\mathbf u+\mathbf v)\cdot(\mathbf u+\mathbf v) \cr &=2+2\mathbf u\cdot\mathbf v \cr &=\boxed{2+2\cos\theta} \end{aligned}
$$

Can recover angular information just by combining two directional messages and multiplying resulting representation with itself (magnitude).

## MACE

[**MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields (2022)**](https://arxiv.org/abs/2206.07697)

**Spherical harmonics** - like Fourier basis functions on the surface of a sphere

Fourier expansion represents a complex function using combinations of increasingly high-frequency sinusoidal functions

![](assets/Basics/file-20261221184758461.png)

Spherical harmonics represents angular patterns using increasingly sophisticated directional basis functions. ex. l=0 - scalar, isotropic information. l=1 vector-like information. l=2 quadrupolar information.

Number of components for each degree is 2l + 1.

For $l_{\max} = 2$, we have 1 + 3 + 5 = 9.
128 channels for each degree, representation now contains 128 x 9 = 1152 numbers per atom, an equivariant embedding

Each group of components transforms in prescribed way under rotation. Can think of spherical harmonics as geometric feature extractor that measures the spatial distribution of neighboring atoms at different angular resolutions.

Can construct directional representation by evaluating these functions for every neighboring atom and combining them with learned weights:

$$
A_{i,\ell m}=\sum_{j\in\mathcal N_i} w_{ij}Y_{\ell m}(\hat{\mathbf r}_{ij})
$$

**Tensor products**
- Can combine two vectors a and b with dot product ($\mathbf a\cdot\mathbf b$) -> scalar, cross product ($\mathbf a\times\mathbf b$) -> axial vector, and outer product ($\mathbf a\mathbf b^\top$) -> second-order tensor.
- In equivariant neural networks, use tensor products to combine representations while maintaining appropriate transformation properties - can construct new geometric relationships from geometric features

ex. atom has $k$ neighbors - want to compute relationships between pair of neighbors
If you did straightforward approach, requires $O(k^2)$ pair combinations:

$$
B_i=\sum_j\sum_k f_{ij}f_{ik}
$$

Can rewrite as: $B_i= \left(\sum_j f_{ij}\right) \left(\sum_k f_{ik}\right)$

Can aggregate all neighbor features $A_i=\sum_j f_{ij}$

Then calculate $B_i=A_iA_i$
So cost of neighbor aggregation is now linear in the number of neighbors, followed by a product on the aggregated representation - MACE generalizes this algebraic observation to equivariant tensor features, using structured contractions and learned coefficients

MACE can integrate neighbor features to A_i, then compute two-body (A_i), three-body (A_i x A_i), and four-body (A_i x A_i x A_i), combine with learned combinations, and update atom features.

Two-body - distance between two atoms
Three-body - angle formed by three atoms
Four-body - relationship among four atoms

MACE key achievement: increase body order independently of simply adding more message-passing layers.

## UMA

Foundation model scaling - build a single model that can handle everything! (molecules, materials, catalysts, molecular crystals, other chemical systems) - trained on 500M atomic structures - based on **eSEN**, equivariant message-passing network

Inputs: atomic numbers, positions, charge/spin/task -> equivariant features

UMA - use spherical harmonic representation and eSCN convolutions

**Mixture of Linear Experts** 

Conventional MoE calculates: $y=\sum_k\alpha_k f_k(x)$ - each expert is a neural net with its own params
UMA uses linear experts: $y=\sum_k\alpha_kW_kx$ - so there is no non-linear activation function

Can rearrange as: $y= \underbrace{\left(\sum_k\alpha_kW_k\right)}_{W^*}x$, Therefore: $\boxed{y=W^*x}$
Can combine all expert weights into single effective weight matrix before inference

Router depends on system-level information (fixed per system), including elemental composition, total charge, spin, DFT task.

Therefore, architecture can precompute expert mixture once and reuse it for millions of simulation steps. Combined weights $W^*$

UMA approach: increase model capacity, keep per-step computational cost low.

## AllScAIP

Can standard Transformers be used to reduce dependence on explicitly equivariant architectures, increase GPU efficiency

Instead use neighborhood self-attention, each atom gathers neighboring interactions into small sequence - perform multi-head attention

Given $N$ atoms with $\leq k$ neighbors, input is: $[N,k+1,d]$

Different neighboring interactions can attend to one another

Model can learn relationships between two neighbors of  a central atom, including angular relationships

All-to-all node attention - after processing local environments, extracts embedding for each atom, then applies global self-attention across all atoms, before updating atomic embeddings

Directly addresses a limitation of local message-passing models

Some other mechanisms:
- Legendre angular encoding (LAE) supply angular information to neighborhood attention
- Euclidean rotary position encoding (ERoPE) - supplies distance dependent information to global attention

Global attention has problem of $O(N^2)$ global attention pairs for numbers of atoms. Efficient attention kernels can reduce memory traffic/intermediate storage, but dense attention still performs quadratic pairwise computation - so this blows up for very large numbers of atoms.

## Coarse graining

Architecture that can operate at several spatial resolutions - individual atoms/local chemical groups/larger structural regions/multi-scale communication

**Hierarchical neural computation** - keep physical atoms in sim, temporarily pool atomic representations into coarser latent representations inside the network - model still can return forces for every atom

**Coarse-grained molecular dynamics** - replace groups of physical atoms with effective particles and simulate those particles directly - can perform larger integration timesteps, but now model must account for degrees of freedom that have been integrated out, by learning effective free  energy

Some relevant papers:
- [MuSE — Machine Learning Multiscale Interactions, 2026](https://arxiv.org/abs/2605.25710)
- [CGnets — Machine Learning of Coarse-Grained Molecular Dynamics Force Fields](https://arxiv.org/abs/1812.01736)



