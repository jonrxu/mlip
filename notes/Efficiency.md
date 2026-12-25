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

##  Learned soft pooling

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

## Attention routing

Cartesia AI had a recent paper called [Ark](https://github.com/goombalab/ark) where they challenge the idea that in LLMs, you need every token to be retrievable through softmax attention (basically not all tokens are created equal, same idea!)

(Side note: other open-source LLMs have used their own mechanisms for this, including DeepSeek Sparse Attention - where a lightning indexer can computes a cheap similarity score between current query and previous tokens, and then restrict standard attention to selected top-k (2048) tokens (feels reminiscent actually of Chi Zero's spatial sparse attention) - and Kimi Delta Attention - which is a learned mechanism for selective forgetting and correction/updates, among other ideas like learned coarse-graining, Compressed Sparse Attention (CSA), etc. I simply refer to Ark because I saw it most recently on Twitter and I haven't familiarized myself with all the other approaches.)

Traditional Transformer attention: $o_i= \frac{ \sum_j \exp(q_i^\top k_j)v_j }{ \sum_j \exp(q_i^\top k_j) }$, where every key/value is retained/cached. Great for precise retrieval, but memory grows with sequence length - difficult to encode ultra-long sequences.

**Linear attention** - uses factorized similarity kernel $K(q,k)=\phi(q)^\top\phi(k)$ as a proxy for true attention

$$
K(q_i,k_j)=\exp\left(\frac{q_i^\top k_j}{\sqrt d}\right)
\quad \Longrightarrow \quad \boxed{K(q_i,k_j)=\phi(q_i)^\top\phi(k_j)}
$$

Attention operation reorganized into the following:

$$
o_i^\top= \frac{ \sum_j\phi(q_i)^\top\phi(k_j)v_j^\top }{ \sum_j\phi(q_i)^\top\phi(k_j) } \quad \Longrightarrow \quad
o_i^\top= \frac{ \phi(q_i)^\top \left(\sum_j\phi(k_j)v_j^\top\right) }{ \phi(q_i)^\top \left(\sum_j\phi(k_j)\right) }
$$

Since $\phi(q_i)$ doesn't depend on $j$. If we define memory matrix $S=\sum_j\phi(k_j)v_j^\top$ and normalization vector $z=\sum_j\phi(k_j)$, then attention becomes:

$$
o_i^\top=\frac{\phi(q_i)^\top S}{\phi(q_i)^\top z}
$$

Crucially, neither $S$ nor $z$ depends on the current query. So our query can match tokens that have already been recorded in the weight matrix, and then it will return the average without storing each token individually. Thus, entire history can be represented through aggregate state. "Linear" state feels like a misnomer here, since if attention is quadratic, then linear should mean it scales linearly *with* sequence length, but here it is just a fixed attention state!

The drawback is that it can lose the ability to retrieve specific individual tokens and the memory state can become overwhelmed as the sequence length grows - especially for a small memory state.

Ark solves this by introducing a learned router that decides which memory each token should enter, independent across layers and KV groups.

<img src="assets/Efficiency/file-20261223183126792.png" width="442">

For each token $j$ in the sequence, we have hidden representation $x_j\in\mathbb R^d$. The router is a learned linear projection followed by sigmoid: $\tilde r_j=\sigma(W_Rx_j)$ where $W_R\in\mathbb R^{1\times d}$, and the output is a single scalar between 0 and 1. Each layer and KV group (multiple query heads share same keys and values) has its own router parameters.

Choice of memory depends on threshold $\tau$, 

$$
r_j= \begin{cases} 1 & \tilde r_j>\tau \cr 0 & \tilde r_j\leq\tau \end{cases}
$$

- $r_j=1$: Store the token's key and value individually in the KV cache.
- $r_j=0$: Compress the token into recurrent memory.

Routing decision made ahead of time when token is written into memory, before model knows what future queries will be.

Can combine them using a binary routing variable:

$$
K_{ij}= r_j\underbrace{\exp(q_i^\top k_j)}_{\text{Exact memory}} + (1-r_j)\underbrace{\phi(q_i)^\top\phi(k_j)}_{\text{Recurrent memory}}
$$

When $r_j=1$, the linear term disappears, and when $r_j=0$, exponential term disappears. Thus the attention output becomes the following (both memory pathways have the same normalization denominator):

$$
o_i=\frac{\sum_{j\leq i}K_{ij}v_j} {\sum_{j\leq i}K_{ij}}
$$

Ark modifies the linear attention state by incorporating the router:

$$
S_t=f_tS_{t-1} +(1-r_t)\phi(k_t)v_t^\top, \qquad
z_t=f_tz_{t-1} +(1-r_t)\phi(k_t)
$$

$f_t$ is a learned temporal decay factor, so the recurrent state will always undergo some decay even when incoming token is routed to KV memory. It's like fading memory - its influence is stronger when fresh and newly written information is present. When $r_t$ is set to 0, then we just do the same normal update as linear attention.

Router must figure out how to balance between keeping the attention behavior of full softmax attention and minimizing the number of tokens stored in KV cache. So it is trained with these losses: $\mathcal L_{\text{router}} = \lambda_{\text{approx}}\mathcal L_{\text{approx}} + \lambda_{\text{budget}}\mathcal L_{\text{budget}}$. Naturally, full softmax attention is a teacher because it would hypothetically have the best or idealized form of memory (full attention definitely beats a fixed memory state). So the teacher distribution is (ignoring temporal decay):

$$
P_{ij}^{\exp} = \frac{\exp(q_i^\top k_j)} {\sum_{u\leq i}\exp(q_i^\top k_u)}
$$

Linear attention distribution swaps out the strict attention with the learned kernels:

$$
P_{ij}^{\text{lin}} = \frac{\phi(q_i)^\top\phi(k_j)} {\sum_{u\leq i}\phi(q_i)^\top\phi(k_u)}
$$

For approximation loss, a hard threshold used in the routing equation isn't differentiable in a useful way for gradient-based training, so instead we use the continuous sigmoid score $\tilde r_j$:

$$
M_{ij}= \tilde r_jP_{ij}^{\exp} + (1-\tilde r_j)P_{ij}^{\text{lin}}
$$

For example, if a given token gets a router score of 0.9, and the original full softmax attention score was 0.75 and the linear attention score was 0.25, then $M_{ij} = 0.70$. Since every token has a different routing score, we must renormalize the probability distribution so that everything sums to 1.0, which allows us to compute KL divergence loss.

From there, you can compare full softmax distribution with approximated distribution:

$$
\mathcal L_{\text{approx}} = \frac{1}{|\mathcal Q|} \sum_{i\in\mathcal Q} D_{\mathrm{KL}} \left( P_i^{\exp}\parallel\widetilde P_i \right), \qquad
\text{where} \quad D_{\mathrm{KL}}(P\parallel Q) = \sum_jP_j\log\frac{P_j}{Q_j}
$$

Example:

<img src="assets/Efficiency/file-20261223221613992.png" width="462">

Here, just sample 10 query positions per sequence to calculate auxiliary loss, so you don't need to compute full attention teacher for every query. The router will gradually learn which token representations tend to require exact retrieval and what can be summarized. To prevent literally all the tokens from being put into the KV cache (which is what the naive auxiliary loss would force), you can add a compression budget - target at least 90% of entries being compressed into recurrent memory $c_{\text{target}}=0.9$. Compression fraction is $c_{\text{actual}} = \frac{1}{N}\sum_{j=1}^N(1-r_j)$. The budget loss is then $\mathcal L_{\text{budget}} = \max(0,c_{\text{target}}-c_{\text{actual}})^2$. Compression is measured per sequence across all the layers, KV groups, and token positions *together*, so the model can use its computational budget very unevenly depending on the layer. (Penalty weight also adapts during inference, as there isn't a hard 10% limit then.) So complete router objective is:

$$
\mathcal L_{\text{router}} = \underbrace{ \lambda_a D_{\mathrm{KL}} (P^{\exp}\parallel\widetilde P) }_{\text{Preserve attention accuracy}} + \underbrace{ \lambda_b\max(0,0.9-c_{\text{actual}})^2 }_{\text{Encourage compression}}
$$

So conceptually, the soft routing mixture is what enables the first term of minimizing the KL  divergence (and thus preserving attention accuracy), and the hard routing decisions is what determines the compression penalty. This router training is held separate from backbone training.

During inference, every query reads from both memories. New query will perform softmax attention with all the tokens in the KV memory (about 10x less tokens than usual, so a big improvement in efficiency), as well as recurrent memory - queries the compressed representations in the linear attention state, as shown above. The outputs are then combined using shared normalization denominator. At the same time, the new token's own router decides where its own key and value will be stored for future queries.

Overall, around 90% less memory consumed than regular Transformers, 3.8x decoding speedup over FlashAttention-4 at 64k context for 2B model (still need to demonstrates this works more broadly at scale I think).

## H-Net

From the same research lineage and Cartesia AI:
[Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955) (ICLR 2026)

H-Net compresses input sequence into fewer representations, process representations with deeper network, and then reconstruct original resolution.

![414](assets/Efficiency/file-20261224115524843.png)

Tokenization - usually trained separately from the language model, segmentation rules **fixed** during language-model training, tokenizer cannot directly optimize segmentation for downstream prediction accuracy.

Increasing sequence length 4x corresponds to 16x more pairwise attention computation with vanilla Transformer and 4x more token-wise computation (linear projections and MLP). H-Net asks rather than tokenization if you can start with raw bytes, compress them internally, and use most of model's computational capacity for compressed sequence.

**Encoding**

Start from an input of 8 bytes. Can use embedding table that maps each of 256 bytes to an embedding: $W_{\text{emb}}\in\mathbb R^{256\times512}$, such that $x_t=W_{\text{emb}}[B_t]$ and the resulting tensor is $X\in\mathbb R^{8\times512}$

Pass these embeddings through a shallow encoder: $\hat X=\mathcal E(X)$
This is very interesting. The encoder produces contextualized representations, where the subsequent token representations are informed by the previous tokens (the full sequence up to that token). Note that the full sequence length remains unchanged ($\hat X$ is the same length as $X$), it's just that the following representations encode information from multiple preceding bytes.

ex. A built from A, B built from AB, C built from ABC, etc.

State space models are able to process each byte efficiently while building up contextual information, as they continuously update an internal state as they process the sequence. Previous state plus current byte produces the new state $s_t=f_\theta(s_{t-1},x_t)$, while the new token  representation comes from the new state $\hat x_t=g_\theta(s_t)$ (feels kind of like an LSTM). The paper specifically uses Mamba-2 encoders - recurrent compression mechanism is very good at building representations that summarize multiple preceding inputs. This is key to the whole idea of compression itself (learn from context)!

**Dynamic chunking**

Imagine you have a new contextualized embedding vector: $\hat X= \begin{bmatrix} \hat x_1 \cr \hat x_2 \cr \vdots \cr \hat x_8 \end{bmatrix}$
Now the neural network can decide what positions should be moved downstream to expensive main network, or when a new chunk should begin, via a **routing module.** For example, the representations of the byte characters within a word might be very contextually similar, but when there is a space between words, the representations may change a lot. The paper identifies this by comparing adjacent embeddings using learned projections.

$$
q_t=W_q\hat x_t, \quad k_t=W_k\hat x_t
$$

So for each byte token, we pass through a new query and key matrix to recover a new key/query  vector. But rather than comparing every query vs. every key, we only compare current query $q_t$ with previous position's key $k_{t-1}$ (since we only need to detect when a new chunk should occur).

Calculate cosine similarity $\frac{q_t^\top k_{t-1}} {\Vert q_t\Vert\Vert k_{t-1}\Vert}$, which outputs scaled dot product between [-1, 1] , and then convert this into boundary probability $p_t= \frac12 \left( 1- \frac{q_t^\top k_{t-1}} {\Vert q_t\Vert\Vert k_{t-1}\Vert} \right)$, which is between 0 and 1. A cosine similarity of 1 -> boundary probability of 0, cosine similarity of -1 -> boundary probability of 1, so  basically very distinct tokens will have a higher likelihood of a boundary probability. Importantly, the neural net learns through $W_q$ and $W_k$ what contextual changes require additional computation.

Usually a boundary rule is set: $b_t=\mathbb 1[p_t\geq0.5]$, where the first position is always selected $p_1 = 1$ (i.e. the first position is always the start of a "new chunk"). From this, you can get a binary mask over the token sequence, (0s and 1s denoting when to add boundaries) - from this the router knows where the expensive network should perform update.

Next is **downsampling**, which is to condense all those separate byte tokens into a single representation for the downstream neural network to be able to use. A naive approach could be simple averaging of all elements inside a chunk. The paper instead directly selects for representations at the boundary, $Z=\hat X[\mathbf b=1]$, such that it will use only the first representation within each chunk! This appears like it is discarding information, BUT:
- Encoder has already processed the previous bytes and contextualized it in the latest representation - encoder only puts in information for previous tokens, since H-Net is causal.
- Residual connection - all original encoder outputs are kept in a separate pathway for residual connection.

This compressed sequence is then passed into the main computationally expensive part of the architecture, $\hat Z=\mathcal M(Z)$. The main network can alternatively be a standard Transformer, state space model, or even an H-Net (recursive H-Nets!). The main advantage of this whole preceding procedure is that you now have much less tokens you need to process (though the gains must be compared to BPE tokenization). A compression factor of 10x, for example, can have up to 100x attention pair reduction relative to native attention over bytes.

**Dechunking**

Finally, after passing through the main transformer, we need to dechunk back to original set of representations. Dechunking starts with the **smoothing module** - during routing module, routing is discrete (basically an index variable chosen from $p_t$), which is problematic for gradient based training. So a tiny change in routing probability can cause a very different chunking decision.

Paper introduces: $\bar z_a=P_a\hat z_a+(1-P_a)\bar z_{a-1}$
where $P_\alpha$ is boundary probability of chunk $\alpha$, $\hat z_a$ is main network output, and $\bar z_{a-1}$ is previous chunk's smoothed output from the neural network.

The idea is that if the router is very confident this is a meaningful boundary, $P_\alpha$ is very high and the new representation will be used almost entirely. Otherwise, it will use more of the previous representation (i.e. that means the representation likely is part of the same ongoing chunk).

ex. if there are three compressed tokens, and the main network outputs 10, 15, 20, for each of them, and the boundary confidence is 1.0, 0.9, and 0.2, then the following chunked representations will be as follows: 1(10), 0.9(15) + 0.1(10) = 14.5 (mostly still the second token's embedding because it is classified by the router as a different chunk), and then 0.1(20) + 0.9(15) = 15.5 (because the router has still classified it as part of the second chunk).

From there, we are able to restore original sequence length via **upsampling**, combining our original boundary indicators with our newer compressed tokens. Given $b=[1,0,1,0,0,1,0,0]$, we can take cumulative sum:

$$
a_t=\sum_{j=1}^{t}b_j, \quad \Longrightarrow \quad a=[1,1,2,2,2,3,3,3]
$$

Then applying $\tilde z_t=\bar z_{\sum_{j=1}^t b_j}$, we get: [10, 10, 14.5, 14.5, 14.5, 15.5, 15.5, 15.5]

One other mathematical trick used to improve gradient propagation is to define confidence of each routing decision as:

$$
c_t= \begin{cases} p_t & b_t=1 \cr 1-p_t & b_t=0 \end{cases}
$$

So $c_t$ is always positive and always above 0.5, but it is near 1 when high confidence and near 0.5 when low confidence. Then, we have $\mathrm{STE}(c_t) = c_t+\mathrm{stopgrad}(1-c_t)$, where during the forward pass it acts like a constant but during the backprop pass it behaves more like a variable. ex. when $c_t=0.8$ we have STE(0.8) = 1 always, but when we take the derivative, the second term is always zero, and the first term is preserved as 1.

After upsampling, we have reconstructed representations $\tilde z_t$, the paper then multiplies each representation by its STE confidence $z_t^{\mathrm{out}}=\mathrm{STE}(c_t)\tilde z_t$. During forward pass, this doesn't change anything, so the outputs of the reconstructed representations are fixed, however during backprop, treating $\tilde z_t$ as fixed for this gradient path, the gradients are exactly $\tilde z_t$, as $\frac{\partial z_t^{\mathrm{out}}}{\partial c_t}=\tilde z_t$.

Now you have reconstructed sequence to original length, but many of the positions now have identical upsampled representations. The residual connection comes in handy here, because you can combine the upsampled representation with the original contextualized byte embedding, as so: $u_t=\tilde z_t+W_{\text{res}}\hat x_t$

Even though two tokens may receive the same coarse representation, they still have their original distinct fine-grained representations - decoder then processes the combined sequence $Y=\mathcal D(U)$. And then the output projection produces a probability distribution over next byte:

$$
P(B_{t+1}\mid B_{\leq t}) = \mathrm{softmax}(W_{\text{out}}y_t)
$$

**Training objective**

The main technical consideration of the router is similar to the one for Ark, which is that without any bounds, the network could learn to retain every byte-level representation and avoid compression - alternatively it could instead just compress too much and then lose info. So like in Ark, they introduce a target compression ratio or loss ratio.

ex. let's say you want to compress the sequence by sixfold. The retention fraction is $F=\frac1L\sum_{t=1}^{L}b_t$, and the average boundary probability is thus $G=\frac1L\sum_{t=1}^{L}p_t$. The ratio loss equation can be defined as:

$$
\mathcal L_{\text{ratio}} = \frac{N}{N-1} \left[(N-1)FG+(1-F)(1-G)\right]
$$

where $\frac{\partial\mathcal L_{\text{ratio}}}{\partial G} = \frac{N}{N-1}(NF-1)$. When F > 1/N, that means the gradient is positive, which has the effect of wanting to reduce boundary probabilities. When F < 1/N, gradient is negative, so effect is to increase boundary probs.

So the overall training objective here is just the original autoregressive objective plus a certain weighted ratio objective. $\mathcal L= \mathcal L_{\text{autoregressive}} + \alpha\mathcal L_{\text{ratio}}$. In this case, the paper uses $\alpha = 0.03$. Now the model can identify where to place boundaries using next-byte prediction objective along with some compression regularization.

**Two-stage H-Net** - can put recursive H-Nets inside each other, for example the first stage can retain whitespace and early characters in words, second stage can then capture larger words and multiple-character patterns.

In summary, while Ark is mainly targeting reducing the quadratic attention computational cost, H-Net is instead aiming to reduce the amount of tokens you need to process in the beginning at all, so that you can overall use less tokens for both attention and FFN.

## From tokens to atoms

The main limitation I see in terms of transferring these architectural innovations to atomic systems is that while certain language tokens are not at all very important for a given task, hence they can be stuffed into a linear state without much worry, that may not be the case for atoms, where if you tried the same approach, that would be the equivalent of saying can you approximate the water molecule's interactions by taking the "average" atom of its surroundings and doing attention between these two pairs, which just feels fundamentally wrong. Really the question is whether the linear state is descriptive enough to recover enough information to make the atoms be able to move properly, keeping enough distinct information for the atoms to be able to recover its own forces accurately enough.

But I do like in principle the idea of separating two forms of interactions: individually resolved attentions (standard attention), where you preserve detailed atom representations for interactions needing high precision (e.g. bond formation, hydrogen bond rearrangements, strongly interacting ligand), vs. spatially compressed interactions (linear attention state), where you can aggregate redundant representations into localized memory states. In particular, computational resolution should depend on what interaction and atoms are being modeled (something that I posit the neural network can learn automatically, in the same sense that it can learn better forms of tokenization or attention on the fly). H-Net adds another dimension of improvement by enabling compressed representations so we don't need to perform as extensive computation on areas we don't need.

Another idea is if two tokens have very similar representations, perhaps there is a way to simplify the level of computation needed by reusing FFN results. ex. given similar tokens $h_i=\bar h+\delta_i$, we can use first-order Taylor approximation: $\mathrm{FFN}(h_i) \approx \mathrm{FFN}(\bar h) + J_{\mathrm{FFN}}(\bar h)\delta_i$. Each individual differences can be handled through a cheaper learned residual network.

One challenge would be that, in any kind of routing-based system similar to the ones above, we would have to preserve smooth forces - a very tiny change in atomic coordinates could switch the computational pathway, which could create discontinuous energy or force predictions. You can adjust for this with smooth gating that goes to zero - the charged routing decision itself contributes to forces. Another issue is that soft clustering can be discontinuous and problematic for cases where atoms are frequently mobile and exchange neighbors a lot, such as in liquids.

And perhaps the biggest open issue is not related to spatial compression but temporal compression - even at max representation efficiency that still leaves open the timescale problem. Standard MLIPs typically recompute all representations from scratch, is there a way to change the representation based on different environmental settings? For example, could we maintain a spatially indexed latent state representing slowly changing environmental information (similar to an LSTM but a latent state across time perhaps). The main challenge with this is that if the predicted energy is dependent on the history of trajectory (represented by the latent state) $E_t=f_\theta(\mathbf R_t,H_{t-1})$, then the energy isn't a single-valued function of current atomic positions - could break the conservative nature of potential. This definitely remains an open question, and probably harder than spatial compression from an algorithmic standpoint.

