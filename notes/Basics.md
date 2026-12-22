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
