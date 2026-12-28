# Prevalent Boundary Quantum Unique Ergodicity Uniformly Across All Smooth Steklov Fillings

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · December 28, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation metadata](CITATION.cff)

## Theorem 1

Fix a closed connected smooth manifold $Y$ of dimension $n\ge 2$. In the open set of smooth metrics with Anosov geodesic flow there is one Borel exceptional set $E$ that is Haar-null in the real Fréchet space of smooth symmetric two-tensors. One compactly supported probability law for $F$ satisfies

$$
\mathbb P\{g_0+cF\in E\}=0
$$

for each fixed smooth symmetric two-tensor $g_0$ and each nonzero real $c$.

Choose any Anosov metric $g$ outside $E$. Now choose any smooth compact connected Riemannian filling $(X,G)$ with boundary exactly $(Y,g)$. Every sequence of Steklov eigenfunctions, normalized by the boundary $L^2$ norm, has boundary quantum limit equal to Liouville probability on $S_g^*Y$. This includes arbitrary unit vectors in multiple eigenspaces.

The same $E$ works for every classical scalar self-adjoint elliptic pseudodifferential operator $\Lambda$ of order one on half-densities with principal symbol $|\xi|_g$. For any unit domain vectors with $\lambda\to+\infty$ and $\|(\Lambda-\lambda)u_\lambda\|_2=o(1/\log\lambda)$, and every $b\in C_c^\infty(T^*Y)$, one has

$$
(\operatorname{Op}_{1/\lambda}(b)u_\lambda,u_\lambda)
\longrightarrow \int_{S_g^*Y} b\,dm_g .
$$

The operator or filling may depend on $g$ and stays fixed along the sequence. There is no common frequency threshold for the entire operator class. The theorem leaves any prescribed metric undecided and concerns boundary mass only.

## Guide to the proof

- Section 2 truncates the spectrum before squaring and identifies the order-one term that records the geometry of the filling.
- Sections 3 and 4 estimate Jacobi fields with fixed endpoints and prove a small exponential moment bound for centered observables.
- Sections 5 and 6 construct a weighted propagator at logarithmic times, count pairs of nearby geodesic traces and average the remaining pairs over metric perturbations.
- Section 7 takes the supremum over the real corrections and the continuous frequency interval before removing the exceptional set. Section 8 uses polar integration and strip interpolation to identify the limit.
- Section 9 distinguishes a common exceptional set from a common threshold. On negatively curved orientable surfaces, a filling with a product collar shows why an arbitrary positive constant times $1/\log\lambda$ cannot replace the little-oh width.

The related preprints cited in Section 1 provide context. The proof uses no result from them as a hypothesis.

## Reproduction

Run the following commands in this directory. The verification program uses only the standard library of Python 3.8 or later.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -I -B verify.py
tectonic main.tex
~~~

The manifest covers the other six files, including the hidden Zenodo metadata file. Check it before rebuilding, since PDF creation timestamps can change the digest.

The program reports 1,261 checks in 48 groups. It combines rational arithmetic with deterministic numerical examples, including noncommuting Jacobi matrices, a Gaussian integral, derivative counts, vector-valued polynomial evaluation, a finite-state moment estimate and a two-dimensional strip derivative. These checks do not certify the long-time estimates, the Haar-null assertion or quantum unique ergodicity.
