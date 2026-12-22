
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

**Mapping directions to points on a unit circle**
Given 3 vectors with same direction but different magnitudes

Project down to unit sphere removes distance information, leaves just direction. Question is how to construct useful neural network representation of a point on the surface of the sphere.

Simplified example: say instead it is a unit circle, how to represent direction? Naively can just use the angle directly, but then angle 359 and 1 are very close physically but very far apart numerically.

Instead you could use $\phi(\theta)= \begin{bmatrix} \cos\theta \cr \sin\theta \end{bmatrix}$, embedding now becomes continuous around entire circle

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

**3D direction mapping**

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
This is still useful because we can multiply it by something else, like for example distance $R(r_{ij})Y_0(\hat{\mathbf r}_{ij})=R(r_{ij})$, this gives us ordinary distance-dependent scalar feature

For $\ell=1$, 3 components: $Y_1(\hat{\mathbf r}) = \sqrt3 \begin{bmatrix} x \cr y \cr z \end{bmatrix}$
Degree-1 spherical harmonics are just Cartesian coordinates of unit direction vector, multiplied by normalization constant - normalization constant derived from the fact that we want to have $\mathbb E[(cx)^2]=1$, so $c^2\frac13=1$, since $\mathbb E[x^2]=\frac13$ . We generally want spherical harmonic components of different degrees to have comparable numerical scales.

**Equivariance** -
Suppose neighbor is originally at: $\mathbf r=(3,4,0)$. $\hat{\mathbf r}=(0.6,0.8,0)$. So $Y_1(\hat{\mathbf r}) = \begin{bmatrix} 1.039 \cr 1.386 \cr 0 \end{bmatrix}$

Now we rotate entire system by 90 degree around z-axis:

$$
Q= \begin{bmatrix} 0&-1&0 \cr 1&0&0 \cr 0&0&1 \end{bmatrix}
$$


Unit direction becomes $Q\hat{\mathbf r} = \begin{bmatrix} -0.8 \cr 0.6 \cr 0 \end{bmatrix}$ The spherical harmonic now becomes: $Y_1(Q\hat{\mathbf r}) = \begin{bmatrix} -1.386 \cr 1.039 \cr 0 \end{bmatrix}$
Crucially: $\boxed{Y_1(Q\hat{\mathbf r})=QY_1(\hat{\mathbf r})}$ - this is equivariance! When underlying physical system rotates, the features will change predictably.

For higher degrees representing more sophisticated directional representation - take the outer product of a direction vector with itself: $\mathbf u= \begin{bmatrix} x\\y\\z \end{bmatrix}$$\mathbf u\mathbf u^\top = \begin{bmatrix} x^2&xy&xz\\ xy&y^2&yz\\ xz&yz&z^2 \end{bmatrix}$
This matrix is symmetric, such that there are only six unique components: $[x^2,y^2,z^2,xy,xz,yz]$
But since these are unit vector, $x^2+y^2+z^2=1$, so one degree of freedom is redundant, leaving us with 5 independent components.
Degree-two representation corresponds to symmetric traceless tensor: $\boxed{ T(\mathbf u)= \mathbf u\mathbf u^\top-\frac13I }$
Subtraction remove the isotropic scalar contribution. Trace now becomes zero: $\operatorname{Tr}(T)=0$

Visualization of the five degree-2 spherical harmonic components plotted on the unit sphere:
![](assets/Spherical%20harmonics/degreetwo.gif)

Some important features about degree-2 harmonics: detects orientation and angular shape, opposite directions have identical values.
For example: two neighboring atoms opposite one another
Degree 1 features cancel, but degree 2 features reinforce one another (can tell you what axis the neighbors is aligned on) - so higher degree representations are much more useful

Two examples: square planar and tetrahedral (both in 3D)
![490](assets/Spherical%20harmonics/file-20261222124224143.png)

Degree zero: both environment have 4 neighbors - $A_0=\sum_jY_0(\mathbf u_j)=4$ - identical representation

Degree one: both environments balanced around the center: $A_1=\sum_jY_1(\mathbf u_j)=0$

Degree two: square planar, $\sum_j\mathbf u_j\mathbf u_j^\top = \begin{bmatrix} 2&0&0 \cr 0&2&0 \cr 0&0&0 \end{bmatrix}$
vs. regular tetrahedron $\sum_j\mathbf u_j\mathbf u_j^\top = \begin{bmatrix} 4/3&0&0 \cr 0&4/3&0 \cr 0&0&4/3 \end{bmatrix}$

Now the representation is distinct between these two shapes - equivariant neural network can begin to recognize local chemical geometries - distinguish arrangements for different coordination environments, even when number/species/radial distances are identical!

## Representing points geometrically

For each atom, construct continuous density function representing distribution of neighbors
each neighboring atom contributes localized peak $\rho_i(\mathbf r)= \sum_{j\in\mathcal N(i)} \delta(\mathbf r-\mathbf r_{ij})$, where $\delta$ is the Dirac delta function.

Can think of $\rho_i(\mathbf r)$ as a spatial map with a spike wherever a neighboring atom exists and 0 everywhere else.
![344](assets/Spherical%20harmonics/file-20261222133219561.png)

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

![508](assets/Spherical%20harmonics/file-20261222140438634.png)
A bit complicated to look at in one go, but its really just mapping 3 different inputs into neural network representations. First encode the species (element) of atom (oxygen) with a learned embedding vector, then matrix multiply $W_k$ with it. For distance, can sample radial curves and get Bessel basis (for example for 2Å, this was covered in Basics.md), and then run through MLIP to get a representation. Finally, for direction, sample angular pattern with spherical harmonics. This is just repeating the formula that was shown above basically, but then you now incorporate species and learnable radial features.

For incorporating species: our original density function was $\rho_i(\mathbf r)= \sum_j\delta(\mathbf r-\mathbf r_{ij})$. We can add a species-dependent weight according to each spike: $\rho_{ik}(\mathbf r)= \sum_j\underbrace{W_k(Z_j)}_{\text{Learned weight}} \delta(\mathbf r-\mathbf r_{ij})$
Integrating as before: $A_{ik\ell m}= \int\rho_{ik}(\mathbf r) R_{k\ell}(r) Y_\ell^m(\hat{\mathbf r}) \thinspace d\mathbf r$
With Dirac property: $\boxed{ A_{ik\ell m}= \sum_j W_k(Z_j)R_{k\ell}(r_{ij})Y_\ell^m(\hat{\mathbf r}_{ij}) }$ we have recovered MACE expression


Concretely walk through the architecture:
ex. initial configuration is 1000 atoms, 50 neighbors per atom, 50,000 total edges
Number of channels is 128, number of radial basis is 8, max $\ell$ is 2.

Input: positions.shape [1000, 3] , atomic_numbers.shape [1000], edge_index.shape [2,50000]

Compute relative geometry: edge_vectors.shape [50000, 3], edge_distances.shape [50000, 1]

Use e3nn, library underlying MACE implementations: get Y.shape [50000, 9]

Separate these components into Y0 [50,000, 1], Y1 [50,000, 3], Y2 [50,000, 5]

Then calculate learned radial weights:
``radial_features = bessel_basis(edge_distances)`` [50,000, 8]
``radial_weights = radial_mlp(radial_feature)`` [50,000, 128, 3]
one set of weights for each channel and angular degree in this example

Chemical embedding: ``neighbor_features = embedding(atomic_numbers[neighbor])`` [50,000, 128]

Combine geometric information as

