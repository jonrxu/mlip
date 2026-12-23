
MACE equation for spherical harmonics:

$$
\boxed{ A_{i,k\ell m}^{(1)} = \sum_{j\in\mathcal N(i)} R_{k\ell}^{(1)}(r_{ji}) Y_\ell^m(\hat{\mathbf r}_{ji}) W_{kz_j}^{(1)} }
$$

ex. central atom A surrounded by neighboring atoms

Describe each neighbor atom using displacement vector:

$$
\mathbf r_{ij} = \begin{bmatrix} x_j-x_i \cr y_j-y_i \cr z_j-z_i \end{bmatrix}
$$

- Radial information - how far away is neighbor
- Angular information - in which direction is the neighbor

Can separate displacement into distance (magnitude) and direction vector (normalized)

## Mapping directions to points on a unit circle

Given 3 vectors with same direction but different magnitudes

Project down to unit sphere removes distance information, leaves just direction. Question is how to construct useful neural network representation of a point on the surface of the sphere.

Simplified example: say instead it is a unit circle, how to represent direction? Naively can just use the angle directly, but then angle 359 and 1 are very close physically but very far apart numerically.

Instead you could use $\phi(\theta)= \left[\matrix{\cos\theta \cr \sin\theta}\right]$, embedding now becomes continuous around entire circle

Make representation even more rich by introducing higher frequencies, like so:

$$
\phi(\theta)= \begin{bmatrix} 1 \cr \cos\theta \cr \sin\theta \cr \cos2\theta \cr \sin2\theta \cr \cos3\theta \cr \sin3\theta \cr \vdots \end{bmatrix}
$$

![](assets/Spherical%20harmonics/file-20261222110504855.png)

The higher frequency captures different kinds of angular patterns, e.g. twofold angular structure, threefold angular structure. Combination of these basis functions can approximate increasing complex functions around circle.

![](assets/Spherical%20harmonics/spherical.gif)

e.g. suppose function is defined as brightness coming from direction $\theta$,  then we could approximate brightness with a simple function $f(\theta)=50+50\cos\theta$ if it is coming from just one side of the room, or $f(\theta)=50+50\cos2\theta$ if it is coming from two sides of the room

If there are many different sources of light coming from the room, we can combine multiple frequencies (Fourier series):

$$
\begin{aligned} f(\theta)=\mkern5mu&50 \cr &+20\cos\theta \cr &+10\sin\theta \cr &+15\cos2\theta \cr &-5\sin3\theta \cr &+3\cos4\theta \cr &+\cdots \end{aligned}
$$

So given a very descriptive feature vector describing these frequencies, take dot product with le vector of learned weights, learned weights can construct a much more complicated feature (as above) from just these frequencies. In the MLIP context, can be used to approximate atomic density in each direction surrounding the current atom - gives an angular density function. Can represent angular density function with Fourier coefficients in 2D (or spherical harmonic coefficients in 3D)

## 3D direction mapping

in 3D, direction requires $\theta$, the polar angle, and $\phi$, the azimuthal angle

Cartesian mapping is as follows: $x=\sin\theta\cos\phi$, $y=\sin\theta\sin\phi$, $z=\cos\theta$

Spherical harmonics is the Fourier basis functions of the sphere, indexed by integers $\ell$ and $m$

$$
Y_\ell^m(\theta,\phi)
$$

degree $\ell$ - controls angular complexity of representation, higher degrees allow more detailed angular patterns

order $m$ - for given degree $\ell$, there are multiple independent basis functions $m=-\ell,-\ell+1,\ldots,\ell-1,\ell$, totaling $2\ell + 1$ components for each degree

Total # of components up to max degree:

$$
\boxed{ \sum_{\ell=0}^{\ell_{\max}}(2\ell+1) =(\ell_{\max}+1)^2 }
$$

**Spherical harmonic** - function that takes in direction as input and returns number, $Y_\ell^m:S^2\rightarrow\mathbb R$

Imagine just painting the surface of a sphere according to output of a mathematical function

ex. function $f(x,y,z)=x$

![](assets/Spherical%20harmonics/file-20261222113820177.png)

Can visualize the first nine spherical harmonics used by MACe below, where each sphere represents a different mathematical function evaluated at the same direction:

![](assets/Spherical%20harmonics/file-20261222114048260.png)

When moving the azimuth, the x and z values in l=1 change but the y value stays fixed. Different degree capture different patterns of directional variation. Sum of squared components within each degree stays constant however.

For $\ell=0$, only a single component. With MACE's component normalization, $Y_0(\hat{\mathbf r})=1$

Different directions -> same output (1), so this representation is rotationally invariant (no directional information)

This is still useful because we can multiply it by something else, like for example distance $R(r_{ij})Y_0(\hat{\mathbf r}_ {ij})=R(r_{ij})$, this gives us ordinary distance-dependent scalar feature

For $\ell=1$, 3 components: $Y_1(\hat{\mathbf r}) = \sqrt3 \left[\matrix{x \cr y \cr z}\right]$

Degree-1 spherical harmonics are just Cartesian coordinates of unit direction vector, multiplied by normalization constant - normalization constant derived from the fact that we want to have $\mathbb E[(cx)^2]=1$, so $c^2\frac13=1$, since $\mathbb E[x^2]=\frac13$ . We generally want spherical harmonic components of different degrees to have comparable numerical scales.

### Equivariance

Suppose neighbor is originally at: $\mathbf r=(3,4,0)$. $\hat{\mathbf r}=(0.6,0.8,0)$. So $Y_1(\hat{\mathbf r}) = \left[\matrix{1.039 \cr 1.386 \cr 0}\right]$

Now we rotate entire system by 90 degree around z-axis:

$$
Q= \begin{bmatrix} 0&-1&0 \cr 1&0&0 \cr 0&0&1 \end{bmatrix}
$$

Unit direction becomes $Q\hat{\mathbf r} = \left[\matrix{-0.8 \cr 0.6 \cr 0}\right]$ The spherical harmonic now becomes: $Y_1(Q\hat{\mathbf r}) = \left[\matrix{-1.386 \cr 1.039 \cr 0}\right]$

Crucially: $\boxed{Y_1(Q\hat{\mathbf r})=QY_1(\hat{\mathbf r})}$ - this is equivariance! When underlying physical system rotates, the features will change predictably.

For higher degrees representing more sophisticated directional representation - take the outer product of a direction vector with itself:

$$
\mathbf u= \begin{bmatrix} x \cr y \cr z \end{bmatrix}, \quad \mathbf u\mathbf u^\top = \begin{bmatrix} x^2&xy&xz \cr xy&y^2&yz \cr xz&yz&z^2 \end{bmatrix}
$$

This matrix is symmetric, such that there are only six unique components: $[x^2,y^2,z^2,xy,xz,yz]$

But since these are unit vector, $x^2+y^2+z^2=1$, so one degree of freedom is redundant, leaving us with 5 independent components.

Degree-two representation corresponds to symmetric traceless tensor: $\boxed{ T(\mathbf u)= \mathbf u\mathbf u^\top-\frac13I }$

Subtraction remove the isotropic scalar contribution. Trace now becomes zero: $\mathrm{Tr}(T)=0$

Visualization of the five degree-2 spherical harmonic components plotted on the unit sphere:

![](assets/Spherical%20harmonics/degreetwo.gif)

Some important features about degree-2 harmonics: detects orientation and angular shape, opposite directions have identical values.

For example: two neighboring atoms opposite one another

Degree 1 features cancel, but degree 2 features reinforce one another (can tell you what axis the neighbors is aligned on) - so higher degree representations are much more useful

Two examples: square planar and tetrahedral (both in 3D)

<img src="assets/Spherical%20harmonics/file-20261222124224143.png" width="490">

Degree zero: both environment have 4 neighbors - $A_0=\sum_jY_0(\mathbf u_j)=4$ - identical representation

Degree one: both environments balanced around the center: $A_1=\sum_jY_1(\mathbf u_j)=0$

Degree two: square planar, $\sum_j\mathbf u_j\mathbf u_j^\top = \left[\matrix{2&0&0 \cr 0&2&0 \cr 0&0&0}\right]$

vs. regular tetrahedron $\sum_j\mathbf u_j\mathbf u_j^\top = \left[\matrix{4/3&0&0 \cr 0&4/3&0 \cr 0&0&4/3}\right]$

Now the representation is distinct between these two shapes - equivariant neural network can begin to recognize local chemical geometries - distinguish arrangements for different coordination environments, even when number/species/radial distances are identical!

## Representing points geometrically

For each atom, construct continuous density function representing distribution of neighbors

each neighboring atom contributes localized peak $\rho_i(\mathbf r)= \sum_{j\in\mathcal N(i)} \delta(\mathbf r-\mathbf r_{ij})$, where $\delta$ is the Dirac delta function.

Can think of $\rho_i(\mathbf r)$ as a spatial map with a spike wherever a neighboring atom exists and 0 everywhere else.

<img src="assets/Spherical%20harmonics/file-20261222133219561.png" width="344">

$\mathbf r$ is like a movable cursor that you can put anywhere in space, it's a way to see if the atom is at a particular location.

$\mathbf r-\mathbf r_{ij}$ can be thought of as distance or displacement from a given atom $A$ (represented by index $j$, the displacement of $j$ from $i$) - difference is zero exactly when cursor is on the atom

Delta function can represent an infinitely narrow spike with area of one, on a density $\rho(x)$ chart for example. Conceptually - a 3D point cloud centered on atom $i$, need to compress that point cloud to fixed-size representation.

![](assets/Spherical%20harmonics/file-20261222133736205.png)

Delta function has the property that:

$$
\int\delta(x-a)f(x)\thinspace dx=f(a)
$$

The delta function when integrated selects the value of another function at a location.

Ex. function is $f(x)=x^2$. $\int\delta(x-2)x^2\thinspace dx=2^2=4$

So given 3 delta functions: $\rho(x)=\delta(x-2)+\delta(x-5)+\delta(x-8)$

We can solve as:

$$
\begin{aligned} \int\rho(x)f(x)\thinspace dx &=f(2)+f(5)+f(8) \cr &=4+25+64 \cr &=93 \end{aligned}
$$

Integral becomes a summation over atom locations.

**Ordinary Fourier decomposition**: Given function $f(\theta)$, can calculate coefficients by projecting it onto the basis functions:

$$
a_n= \int f(\theta)\cos(n\theta)d\theta , \quad  b_n= \int f(\theta)\sin(n\theta)d\theta
$$

Resulting coefficient says how much of each pattern exist in the original function.

**Spherical harmonic decomposition**: Ue radial and angular basis functions.

$$
A_{in\ell m} = \int \rho_i(\mathbf r) R_n(r) Y_\ell^m(\hat{\mathbf r}) \thinspace d\mathbf r
$$

Think of it like how strongly atoms surrounding $i$ match a particular spatial pattern - $p_i$ where are neighboring atoms? $R$ which distance (separate term since not part of the spherical harmonics equation). $Y_\ell^m(\hat{\mathbf r})$ which angular pattern. Integrate contributions across space. Think like a 3D convolutional filter that detects particular combo of distance and direction.

Substitute in definition of neighbor density:

$$
A_{in\ell m} = \int \left[ \sum_j\delta(\mathbf r-\mathbf r_{ij}) \right] R_n(r) Y_\ell^m(\hat{\mathbf r}) \thinspace d\mathbf r
$$

So now the integral over Dirac delta function just becomes replaced by a summation over fixed points, it's kind of like an indicator variable in some sense but over continuous space.

$$
\begin{aligned} A_{in\ell m} &=\int\rho_i(\mathbf r)f(\mathbf r)\thinspace d\mathbf r \cr &=\sum_j f(\mathbf r_{ij}) \cr &=\sum_j R_n(r_{ij})Y_\ell^m(\hat{\mathbf r}_{ij}) \end{aligned}
$$

This is very close to original MACE equation that we started out with. Key idea - atom's local environment can be represented by coefficients describing radial/angular structure

## Neural networks

Learnable part of MACE asks how to weight/combine geometric features depending on chemical environment.

$$
\boxed{ A_{i,k\ell m}^{(1)} = \sum_{j\in\mathcal N(i)} \underbrace{R_{k\ell}^{(1)}(r_{ji})}_{\text{Learned radial weights}} \underbrace{Y_\ell^m(\hat{\mathbf r}_{ji})}_{\text{Fixed angular basis}} \underbrace{W_{kz_j}^{(1)}}_{\text{Learned chemical embedding}} }
$$

Computation can be roughly traced as the following:

<img src="assets/Spherical%20harmonics/file-20261222140438634.png" width="508">

A bit complicated to look at in one go, but its really just mapping 3 different inputs into neural network representations. First encode the species (element) of atom (oxygen) with a learned embedding vector, then matrix multiply $W_k$ with it. For distance, can sample radial curves and get Bessel basis (for example for 2Å, this was covered in Basics.md), and then run through MLIP to get a representation. Finally, for direction, sample angular pattern with spherical harmonics. This is just repeating the formula that was shown above basically, but then you now incorporate species and learnable radial features.

For incorporating species: our original density function was $\rho_i(\mathbf r)= \sum_j\delta(\mathbf r-\mathbf r_{ij})$. We can add a species-dependent weight according to each spike: $\rho_{ik}(\mathbf r)= \sum_j\underbrace{W_k(Z_j)}_ {\text{Learned weight}} \delta(\mathbf r-\mathbf r_{ij})$

Integrating as before: $A_{ik\ell m}= \int\rho_{ik}(\mathbf r) R_{k\ell}(r) Y_\ell^m(\hat{\mathbf r}) \thinspace d\mathbf r$

With Dirac property:

$\boxed{ A_{ik\ell m}= \sum_j W_k(Z_j)R_{k\ell}(r_{ij})Y_\ell^m(\hat{\mathbf r}_{ij}) }$

we have recovered MACE expression

### Inputs

Given atomic positions, elements, and an input graph for atom neighbor pairs:
- Atomic positions (Cartesian xyz), shape [1000, 3]
- Atomic numbers, shape [1000]
- Edge indices [2, 50000]

$$
\mathbf R= \begin{bmatrix} x_1&y_1&z_1 \cr x_2&y_2&z_2 \cr \vdots&\vdots&\vdots \cr x_N&y_N&z_N \end{bmatrix} \in\mathbb R^{N\times3}, \quad \mathbf Z= \begin{bmatrix} Z_1 \cr Z_2 \cr \vdots \cr Z_N \end{bmatrix} \in\mathbb N^N, \quad \mathcal E= \begin{bmatrix} i_1&i_2&\cdots&i_E \cr j_1&j_2&\cdots&j_E \end{bmatrix} \in\mathbb N^{2\times E}
$$

(Right off the bat here, if you want to do speed optimizations, you can look at coarse-graining methods, which modify the inputs so as to not encode every single atom directly but rather higher-level representations that may be more efficient. Maybe there can be some learned mechanism for condensation as well.)

### Compute relative geometry

For each directed edge $e = (i,j)$, compute 3 quantities:
- Displacement vector $\mathbf r_{ij}=\mathbf r_j-\mathbf r_i$, $\mathbf D\in\mathbb R^{E\times3}$, shape [50,000, 3]
- Distance: $r_{ij}=\Vert\mathbf r_{ij}\Vert_2$, $\mathbf d\in\mathbb R^{E\times1}$, shape [50,000, 1]
- Unit direction: $\hat{\mathbf r}_ {ij} = \frac{\mathbf r_{ij}}{r_{ij}}$, $\hat{\mathbf D}\in\mathbb R^{E\times3}$, shape [50,000, 3]

(Roughly, how far away + in what direction is neighbor)

### Calculate spherical harmonics

Evaluate spherical harmonics using normalized direction: $Y_{e\ell m} = Y_\ell^m(\hat{\mathbf r}_{ij})$ - each angular degree produces $2\ell + 1$ components
- Degree 0: $\mathbf Y_e^{(0)}= \left[\matrix{1}\right]$, $\mathbf Y^{(0)}\in\mathbb R^{E\times1}$ (useful for elemental information)
- Degree 1: using component normalization, $\mathbf Y_e^{(1)} = \sqrt3 \left[\matrix{x&y&z}\right]$, $\mathbf Y^{(1)}\in\mathbb R^{E\times3}$
- Degree 2: using e3nn's component ordering,

$$
\mathbf Y_e^{(2)} = \begin{bmatrix} \sqrt{15}xz \cr \sqrt{15}xy \cr \frac{\sqrt5}{2}(3y^2-1) \cr \sqrt{15}yz \cr \frac{\sqrt{15}}{2}(z^2-x^2) \end{bmatrix}^{\negthinspace\top}, \quad \mathbf Y^{(2)}\in\mathbb R^{E\times5}
$$

Notice $xz, xy, yz$ all present, plus some of the squared terms.

Concatenate all the degrees: $\mathbf Y= \left[ \mathbf Y^{(0)} \mkern5mu\middle|\mkern5mu \mathbf Y^{(1)} \mkern5mu\middle|\mkern5mu \mathbf Y^{(2)} \right]$

Total number of angular components is 9, so final representation of spherical harmonics is: $\mathbf Y\in\mathbb R^{50000\times9}$

### Calculate learned radial weights

First, we can evaluate distances using radial basis functions, specifically in the case of MACE eight Bessel basis functions. Given: $0<r_{ij}<r_c$ (cutoff radius), we have:

$$
b_n(r_{ij})= \sqrt{\frac{2}{r_c}} \frac{\sin\left(\frac{n\pi}{r_c}r_{ij}\right)} {r_{ij}}
$$

(Note also smooth cutoff envelope can be applied too.)

Visualization of the 8 Bessel basis functions (assuming 5Å is the cutoff)

![](assets/Spherical%20harmonics/file-20261222152543974.png)

Resulting representation is:

$$
\mathbf b_e= \begin{bmatrix} b_1(r_{ij}) \cr b_2(r_{ij}) \cr \vdots \cr b_8(r_{ij}) \end{bmatrix} \in\mathbb R^8, \quad \mathbf B\in\mathbb R^{50000\times8}
$$

(Think this is distance representation still basically unchanged, just represented with 8 numbers instead of 1 now).

Now transform with MLP to go from the radial features to a learned radial weight for each combination of channel $k$ and angular degree $\ell$. There are 128 channels per atom, and 3 angular degrees as stated above.

Example architecture (8 -> 64 -> 64 -> 384 (128 x 3)):

$$
\begin{aligned} \mathbf h_1&=\mathrm{SiLU}(\mathbf W_1\mathbf b_e+\mathbf b_1') \cr \mathbf h_2&=\mathrm{SiLU}(\mathbf W_2\mathbf h_1+\mathbf b_2') \cr \mathbf o_e&=\mathbf W_3\mathbf h_2+\mathbf b_3' \end{aligned}
$$

Resulting output is:

$$
\mathbf R_e= \begin{bmatrix} R_{1,0}&R_{1,1}&R_{1,2} \cr R_{2,0}&R_{2,1}&R_{2,2} \cr \vdots&\vdots&\vdots \cr R_{128,0}&R_{128,1}&R_{128,2} \end{bmatrix}
$$

For all edges, we have: $R_{ek\ell}=R_{k\ell}(r_{ij}) \in\mathbb R^{50000\times128\times3}$

Now radial basis index $n$ has been absorbed into learned MLP transformation

### Chemical embeddings

Learnable embedding matrix representing elemental identities, $\mathbf W^{\text{emb}}\in\mathbb R^{S\times K}$, where $S$ is the number of element entries in embedding table, $K$ is embedding length. For each neighboring atom $j$, retrieve corresponding embedding using atomic number $Z_j$.

$$
H_{ek}=W^{\text{emb}}_{Z_j,k}
$$

Here, just think of $H$ as this big matrix representing all the element embeddings for every single one of the neighbors associated with each edge. Precisely, for an edge $e = (i,j)$, $H_{ek} = h_{jk}$. For a single edge, meaning for a single neighbor atom, we have:

$$
\mathbf h_e= \begin{bmatrix} W_{1Z_j}&W_{2Z_j}&\cdots&W_{128,Z_j} \end{bmatrix}
$$

(One row here represents one element embedding pertaining to that specific edge.) For all edges, then, we have: $\mathbf H\in\mathbb R^{50000\times128}$

At this point, now we have all 3 representations for chemical species $H_{ek}$ [50,000, 128], distance $R_{ek\ell}$, [50,000, 128, 3], and direction $Y_{e\ell m}$ [50,000, 9]. (Lmao how they all have different dimensions now. Just from pure dimension sizing alone, it seems distance is the most important determining factor for the representation, which seems broadly speaking correct in relative terms.)

### Combine chemical + geometric information

For each edge/channel/angular degree/component, compute:

$$
\boxed{ M_{ek\ell m} = \underbrace{H_{ek}}_{\text{Species}} \underbrace{R_{ek\ell}}_{\text{Distance}} \underbrace{Y_{e\ell m}}_{\text{Direction}} }
$$

$M$ is the edge message.

First, combine species and radial weights:

$$
P_{ek\ell}=H_{ek}R_{ek\ell}
$$

This is just element-wise multiplication between each specie embedding value and the 3 radial distance values, such that $\underbrace{[50000,128,1]}_ {\mathbf H} \times \underbrace{[50000,128,3]}_ {\mathbf R}$ and $\mathbf P\in\mathbb R^{50000\times128\times3}$

Next, multiply by spherical harmonics. For fixed degree $\ell$, $M^{(\ell)}_ {ekm} = P_{ek\ell}Y^{(\ell)}_ {em}$

For single edge, this is outer product between 128 channel weights and the $2\ell + 1$ angular components. (outer product = multiply every element in first vector by element in second vector)

$$
\mathbf M_e^{(\ell)} = \begin{bmatrix} P_{e1\ell} \cr P_{e2\ell} \cr \vdots \cr P_{e128\ell} \end{bmatrix} \begin{bmatrix} Y_{\ell,-\ell}&\cdots&Y_{\ell,\ell} \end{bmatrix}
$$

As example, for $\ell = 0$, chemical-radial weights are fixed as [E, 128, 1], angular features are [E,1,1], so for each edge, we would multiply each of the 128 numbers by the value of $Y_0$. For $\ell=1$, we would multiply each of 128 numbers by each of the 3 spherical harmonic components, produces 128 x 3 = 384 value per edge. For $\ell = 2$, multiply 128 chemical-radial weights by each of the 5 spherical harmonic components, makes 128 x 5 = 640 values per edge.

Concatenating all degrees gives: $\mathbf M= \left[ \mathbf M^{(0)} \mkern5mu\middle|\mkern5mu \mathbf M^{(1)} \mkern5mu\middle|\mkern5mu \mathbf M^{(2)} \right]$, $\mathbf M\in\mathbb R^{50000\times128\times9}$
- now each directed edge has 1,152 features that integrates the chemical identity, distance, and direction of neighboring atom

### Aggregate over neighboring atoms

Sum messages associated with same central atom $i$ (receiver)

$$
A_{ik\ell m}^{(1)} = \sum_{j\in\mathcal N(i)} M_{(i,j)k\ell m} = \sum_{j\in\mathcal N(i)} W_{kZ_j} R_{k\ell}(r_{ij}) Y_\ell^m(\hat{\mathbf r}_{ij})
$$

Recovers the original MACE equation that we started with.

This summation reduces edge dimension to atom dimension

$$
\underbrace{[50000,128,9]}_{\text{Edge representations}} \quad\xrightarrow{\displaystyle\sum_{j\in\mathcal N(i)}}\quad \underbrace{[1000,128,9]}_{\text{Atomic representations}}
$$

So now representation is aligned with what MACE uses for next step.

## Rotations

What happens to representations when you physically rotate the molecule (say 90 degrees counterclockwise)?

**Degree 0** - scalar - nothing changes

**Degree 1** - vector - use rotation matrix

$$
Q= \begin{bmatrix} 0&-1&0 \cr 1&0&0 \cr 0&0&1 \end{bmatrix}
$$

$$
\begin{bmatrix} x' \cr y' \cr z' \end{bmatrix} = \begin{bmatrix} 0&-1&0 \cr 1&0&0 \cr 0&0&1 \end{bmatrix} \begin{bmatrix} x \cr y \cr z \end{bmatrix} = \begin{bmatrix} -y \cr x \cr z \end{bmatrix}
$$

Irreducible representation - need all 3 components together to handle every possible 3D rotation

**Degree 2** - 5 spherical harmonic functions

Ignoring normalization constants:

$$
h^{(2)}= \begin{bmatrix} xy \cr xz \cr yz \cr x^2-y^2 \cr 2z^2-x^2-y^2 \end{bmatrix}
$$

Suppose rotation of 45 deg. about z-axis

New coordinates are

$$
x'=\frac{x-y}{\sqrt2}, \quad y'=\frac{x+y}{\sqrt2}
$$

Spherical harmonic component $xy$:

$$
\begin{aligned} x'y' &=\frac{x-y}{\sqrt2}\frac{x+y}{\sqrt2} \cr &=\frac{x^2-y^2}{2} \end{aligned}
$$

First spherical harmonic pattern has transformed into 4th spherical harmonic pattern (besides constants)! Five degree-2 components "mix" among themselves - also need all 5 to describe transformation - using 5x5 rotation matrix.

$$
Y_\ell(Q\mathbf u) = D^{(\ell)}(Q)Y_\ell(\mathbf u)
$$

$Q$ says how to rotate physical coordinates, whereas $D^{(\ell)}(Q)$ says how to rotate corresponding features. All n x n, where n is the feature dimensions. These matrices are called **Wigner D matrices**.

### Rotational equivariance

This irreducible property constrains what operations we can perform. Given vector feature $\mathbf v=(x,y,z)$, applying arbitrary nonlinear activation per component $[\mathrm{ReLU}(x), \mathrm{ReLU}(y), \mathrm{ReLU}(z)]$ will break up rotational equivariance.

For a quick example, imagine an atom with two vector channels, each containing 3 spatial components:

$$
H= \begin{bmatrix} x_1&y_1&z_1 \cr x_2&y_2&z_2 \end{bmatrix}
$$

Want to say transform these two vectors into a single vector (or just generally to allow different learned channels to exchange information with one another).

Standard neural net approach: flatten all numbers into a single vector and apply single linear layer. Neural net will learn an arbitrary weight matrix with 18 learnable parameters:

$$
\begin{bmatrix} x' \cr y' \cr z' \end{bmatrix} = \begin{bmatrix} w_1&w_2&w_3&w_4&w_5&w_6 \cr w_7&w_8&w_9&w_{10}&w_{11}&w_{12} \cr w_{13}&w_{14}&w_{15}&w_{16}&w_{17}&w_{18} \end{bmatrix} \begin{bmatrix} x_1 \cr y_1 \cr z_1 \cr x_2 \cr y_2 \cr z_2 \end{bmatrix}
$$

Network in particular is free to combine x, y, z coords however it wants - no inherent understanding of these numbers representing spatial coordinates.

Equivariant linear layer - impose specific structure of weight matrix, with only 2 learnable parameters $a$ and $b$.

$$
\begin{bmatrix} x' \cr y' \cr z' \end{bmatrix} = \begin{bmatrix} \color{blue}{a}&0&0&\color{red}{b}&0&0 \cr 0&\color{blue}{a}&0&0&\color{red}{b}&0 \cr 0&0&\color{blue}{a}&0&0&\color{red}{b} \end{bmatrix} \begin{bmatrix} x_1 \cr y_1 \cr z_1 \cr x_2 \cr y_2 \cr z_2 \end{bmatrix}
$$

Expanding it out:

$$
\begin{aligned} x'&=ax_1+bx_2 \cr y'&=ay_1+by_2 \cr z'&=az_1+bz_2 \end{aligned}
$$

Notably, we don't mix x,y,z coords with one another

Instead you can use scalar gate $\mathbf v'=\sigma(s)\mathbf v$, or like so:

$$
\mathbf v_{\text{out}} =a\mathbf v_1+b\mathbf v_2= \begin{bmatrix} ax_1+bx_2 \cr ay_1+by_2 \cr az_1+bz_2 \end{bmatrix}
$$

Such that the rotation still transforms result correctly. Similarly you can mix 128 vector channels using learned weight matrix, given that you do the same channel mixing for all 3 spatial components. Why is it necessary to have shared weights? Because if you scaled the second coordinate different from the first coordinate, doing a rotation could change the magnitude of predicted physical quantities.