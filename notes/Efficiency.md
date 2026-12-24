How to increase computational efficiency of MLIPs so that they can scale geometrically and (more importantly) temporally? MLIPs are bottlenecked by # of atoms, and the computation required to simulate interactions with other atoms. If we can find a way to reduce or streamline the complexity of handling such large systems, we could potentially expand it to much larger systems without necessarily compromising accuracy. This should be the primary goal of most applied MLIP research.

If we think of a neural network (Transformer) as an approximation to an idealized Kolmogorov compressor, then what the transformer is really doing is trying to compress the data as efficiently as possible, such that the underlying representation can recover the original training data as economically as possible (in layman's terms, it can generalize better). But neural networks often have no such cost attached to the computation required to achieve an ideal compressor (or generate a desired output), because the primary mandate is usually accuracy. So a bigger, more effusive model is on balance better - hence scaling laws and CoT as primary examples of this. This is not the case in MLIPs, where (as we get more accurate approximations of the underlying physical theory) we would gladly trade some accuracy for a leap in efficiency in order to be able to simulate larger, more complex, and longer running molecular systems relevant for the real world. So the neural networks in the MLIP world are approximating a different objective, something akin to Levin complexity - taking into the account both compression optimality and runtime.

In the context of MLIPs, there are two types of redundancy that can possibly be exploited:
- Representational redundancy - many atoms carry similar information about chemical environments. (In fact, in a fully solvated enzyme system, most atoms are very similar.)
- Computational redundancy - we repeatedly perform expensive operations on similar representations, across both network layers and simulation time-steps.

Ex. suppose a protein-ligand complex is simulated in a water box. The whole system is probably at least 70% bulk water, followed by protein backbone, hydrophobic core, ligand binding site, etc. Even an optimized model like χ₀ will process all these atoms through same number of Transformer layers, with same hidden dimension. This just intuitively feels wrong, at least if we are thinking in terms of an *optimal* Levin compressor. Can we allocate computation dynamically across different environments without losing the fidelity of the physical sim (or what we care about in the sim)?

A trivial solution might be to just reduce the embedding for elements that are more common (e.g. for water molecules), but different water molecules can have very different electric fields and environments (e.g. right next to the binding site or an enzyme reaction site, or even being essential to a reaction, like CRISPR Cas9 HNH cut site). We need similarity of information required to predict subsequent physical behavior.

A Transformer really has two main sources of computational cost:

$$
C_{\text{attention}}\sim O(Nkd), \qquad C_{\text{projections+FFN}}\sim O(Nd^2)
$$

$N$ is number of atom tokens, $k$ is number limit of spatial neighbors, $d$ is the hidden dimension

The first expression assumes spatially sparse attention regime at fixed density/cutoff (i.e. not global attention), which is what χ₀ has already done for us. Second is for dense learned projections and the feed forward network.

Some optimization ideas:
- Sparse attention - limit number of interacting token pairs
- Ark-style routing - reduce cost of representing/accessing interactions
- Token compression - reduce number of tokens in expensive network layers

**Learned soft pooling**

Example: suppose have eight atoms represented by 256-dim embedding $H\in\mathbb R^{8\times256}$, and want to compress them into 3 tokens ($Z\in\mathbb R^{3\times256}$).
- Hard pooling - assign atom to 1 of 3 clusters, within each cluster do a forced average. Problematic when atoms move across clusters, causing representations to change abruptly and the predicted energy surface to have discontinuities.
- Soft pooling - atoms can contribute fractionally to nearby coarse tokens. As an example, here every row represents atom probabilities and columns represent coarse token:

$$
S= \begin{bmatrix} 0.95&0.05&0.00 \cr 0.85&0.15&0.00 \cr 0.60&0.40&0.00 \cr 0.20&0.75&0.05 \cr 0.05&0.75&0.20 \cr 0.00&0.40&0.60 \cr 0.00&0.15&0.85 \cr 0.00&0.05&0.95 \end{bmatrix}
$$

Can construct compressed representation through normalized matrix multiplication $Z=D^{-1}S^\top H$, where $D=\mathrm{diag}(S^\top\mathbf1)$ accounts for total assignment weight of each cluster. Also have representative spatial coordinates $\mathbf c_a= \frac{\sum_i S_{ia}\mathbf r_i} {\sum_i S_{ia}}$ which is the weighted position of the clusters, shifting proportionally towards atoms that contribute to them.

We can have a lightweight neural net predict assignment weights:

$$
s_{ia}= \frac{(W_qh_i)^\top(W_kz_a)}{\sqrt d} - \frac{\Vert\mathbf r_i-\mathbf c_a\Vert^2}{2\sigma^2}, \qquad S_{ia}=\mathrm{softmax}_a(s_{ia})
$$

where $h_i$ is the feature embedding of atom $i$, $\mathbf r_i$ is the spatial position in Cartesian coords, $z_a$ is feature embedding of coarse token $a$ (a weighted average of constituent atomic embeddings), and $c_a$ is its spatial position. There is obviously a circular dependency here, but it can be solved with iterative soft clustering, similar in spirit to soft K-means.

Here, the first term determines representational complexity (i.e. are the dot products of the original atom embedding and the new cluster aligned or not), and the second term encourages spatial locality (atoms that are very far apart from the cluster location have very low weight). It is basically cross-attention between atoms and the coarser representations. For larger systems, you would have to do cross-attention with only proximate candidate clusters to prevent computational blowup - accordingly, model would be able to group atoms so that it is useful for energy/force prediction.

With learned soft-pooling, you can still keep a relatively inexpensive atom-level pathway, whereby the Transformer operates on the compressed representation $Z'=T_\theta(Z)$ and then we broadcast contextual information back to the original atoms $H_{\text{context}}=SZ'$ before doing final output.

Then you can combine original representation with the reconstructed context:
$h_i'=h_i^{\text{local}}+ f_\theta(h_i^{\text{local}},h_i^{\text{context}})$. 

And then predict energy and force: $E=\sum_i\mathrm{MLP}(h_i')$, $\mathbf F_i=-\nabla_{\mathbf r_i}E$.

Since pooling is differentiable, we can backprop through the entire pipeline. The main objective here is compressing the internal computational representation of the system, but keeping physical resolution of each atoms (we could push this further to optimize the initial representation, so we don't have to represent each atom individually, but this is a nice first step). The latter step mentioned is more like conventional coarse-grained MD, where groups of atoms are replaced by new proxy particles.

Existing work in this direction: [MuSE, 2026](https://arxiv.org/html/2605.25710v1).