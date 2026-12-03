.. _textures:

Working with crystallographic textures
---------------------------------------

With the help of `orix <https://orix.readthedocs.io/en/stable/index.html>`_, Elasticipy allows to compute averages based
on crystallographic texture (in addition to single orientations; see :ref:`rotations`).

Define and compose textures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Discrete textures
=================
A series of "usual" texture components (e.g. Goss, cube, Brass etc.) are already implemented in Elasticipy:

.. doctest::

    >>> from elasticipy.crystal_texture import DiscreteTexture
    >>> goss = DiscreteTexture.Goss()
    >>> goss
    Crystallographic texture
    φ1=0.00°, ϕ=45.00°, φ2=0.00°

This texture actually consists in a single orientation (as opposed to fibre textures, see below). It can be used to
rotate a stiffness tensor as follows:

    >>> from elasticipy.tensors.elasticity import StiffnessTensor
    >>> C = StiffnessTensor.cubic(C11=186, C12=134, C44=77) # Copper, mp-30
    >>> C * goss
    Stiffness tensor (in Voigt mapping):
    [[186. 134. 134.   0.   0.   0.]
     [134. 237.  83.   0.   0.   0.]
     [134.  83. 237.  -0.   0.   0.]
     [  0.   0.   0.  26.   0.   0.]
     [  0.   0.   0.   0.  77.   0.]
     [  0.   0.   0.   0.   0.  77.]]

Fibre textures
==============
Fibre textures are defined as uniformly distributed orientations around a given axis, leading to a single line when
plotting an Orientation Distribution Function (ODF), hence the name. Therefore, there are three ways to define such
textures.

The first one consists in defining the *uvw* direction to align with a given axis (related to the sample coordinate
system). For instance, let's consider the texture such that the <111> direction is aligned with the Z axis:

    >>> from elasticipy.crystal_texture import FibreTexture
    >>> from orix.crystal_map import Phase
    >>> from orix.vector.miller import Miller
    >>>
    >>> phase = Phase(point_group='m-3m')   # Cubic symmetry
    >>> m = Miller(uvw=[1,1,1], phase=phase)
    >>> fibre_111 = FibreTexture.from_Miller_axis(m, [0,0,1])
    >>> fibre_111
    Fibre texture
    <1. 1. 1.> || [0, 0, 1]

Actually, this texture is usually referred to as the γ fibre; therefore, a quicker way to define it is to use:

    >>> gamma = FibreTexture.gamma()

This kind of shortcut also exists for alpha and epsilon textures
(see `here <http://pajarito.materials.cmu.edu/lectures/L23-Metal_Textures-Torsion_BCC-part2.pdf>`_) for details).

The third way is to use two (out of the three) Bunge-Euler angles to define the fix angles (assuming that the
orientations are uniformly distributed over the remaining angle). E.g.:

    >>> fibre_phi2 = FibreTexture.from_Euler(phi1=0., Phi=0.)
    >>> fibre_phi2
    Fibre texture
    φ1= 0.0°, ϕ= 0.0°

Then, the average stiffness resulting from such orientation distribution can be estimated from Voigt, Reuss or Hill
method by integration over the all possible rotations. E.g.:

    >>> Chill = C.Hill_average(orientations=fibre_phi2)

One can check that this results in a transversely isotropic behaviour by plotting the values of the Young modulus in
planar sections. The full code is:

.. plot::

    >>> from elasticipy.tensors.elasticity import StiffnessTensor
    >>> from elasticipy.crystal_texture import FibreTexture
    >>>
    >>> C = StiffnessTensor.cubic(C11=186, C12=134, C44=77)
    >>> fibre_phi2 = FibreTexture.from_Euler(phi1=0., Phi=0.)
    >>> Chill = C.Hill_average(orientations=fibre_phi2)
    >>> E = Chill.Young_modulus
    >>> fig, ax = E.plot_xyz_sections()
    >>> fig.show()

Composite textures
==================
Different textures can be composed together to create a ``CompositeTexture`` object. For instance, if we consider a
a cubic material which exhibits 40% of uniform texture, 30% of <111>||[0,0,1] and balanced copper texture, we can do the
following:

    >>> from elasticipy.crystal_texture import UniformTexture
    >>> t = 0.4 * UniformTexture() + 0.3 * fibre_111 +  0.3 * DiscreteTexture.copper()
    >>> t
    Mixture of crystallographic textures
     Wgt.  Type      Component
     ------------------------------------------------------------
     0.40  uniform   Uniform distribution over SO(3)
     0.30  fibre     <1. 1. 1.> || [0, 0, 1]
     0.30  discrete  φ1=90.00°, ϕ=35.26°, φ2=45.00°

Again, the Hill average can be computed as follows:

    >>> C.Hill_average(orientations=t)
    Stiffness tensor (in Voigt mapping):
    [[229.93 115.01 109.06   0.     0.23  -0.  ]
     [115.01 224.61 114.38  -0.     6.85   0.  ]
     [109.06 114.38 230.56   0.    -7.07  -0.  ]
     [  0.    -0.     0.    47.45   0.     6.62]
     [  0.23   6.85  -7.07  -0.    43.01  -0.  ]
     [  0.     0.    -0.     6.62   0.    47.45]]

.. _mtex_odfs:

MTEX ODFs
=========
If you already defined your texture as an Orientation Distribution Function (ODF) with the
`Python port of MTEX <https://github.com/mtex-toolbox/pymtex>`_ (``pip install mtex``, requires Python >= 3.12),
you can wrap it in a :class:`~elasticipy.crystal_texture.MTEXTexture` to compute texture-weighted averages
(Voigt, Reuss, Hill) directly from the MTEX ODF:

.. code-block:: python

    from mtex import symmetry, fibreODF, vector3d, degree
    from elasticipy.crystal_texture import MTEXTexture
    from elasticipy.tensors.elasticity import StiffnessTensor

    cs = symmetry('m-3m')
    odf = fibreODF(vector3d(1, 1, 1), vector3d(0, 0, 1), halfwidth=10*degree)  # <111> || Z fibre

    C = StiffnessTensor.cubic(C11=186, C12=134, C44=77)  # Copper, mp-30
    C_voigt = C.Voigt_average(orientations=odf)
    C_reuss = C.Reuss_average(orientations=odf)
    C_hill = C.Hill_average(orientations=odf)

Any ODF defined with MTEX can be used (``unimodalODF``, ``fibreODF``, ``uniformODF``, ``BinghamODF``, or an ODF
estimated from EBSD data with ``calcODF``). By default, the ODF-weighted mean is estimated by random sampling:
orientations are drawn from the ODF and the rotated tensors are averaged. To control the accuracy and the
reproducibility of the estimate, wrap the ODF explicitly in a :class:`~elasticipy.crystal_texture.MTEXTexture`
with the ``num_samples`` and ``seed`` arguments, e.g.
``C.Hill_average(orientations=MTEXTexture(odf, num_samples=50000, seed=42))``. Such a texture can also be mixed
with other texture components, e.g. ``MTEXTexture(odf) + DiscreteTexture.Goss()``.

Alternatively, the integral over SO(3) can be computed deterministically by quadrature, on a grid covering the
fundamental zone (the Euler space reduced by the crystal symmetry), with ``method='quadrature'``:

.. code-block:: python

    C_voigt = C.Voigt_average(orientations=odf, method='quadrature', resolution=5, degrees=True)
    C_reuss = C.Reuss_average(orientations=odf, method='quadrature', resolution=5, degrees=True)
    C_hill = C.Hill_average(orientations=odf, method='quadrature', resolution=5, degrees=True)

Under the hood, the ODF is evaluated on a regular SO(3) grid (built with the crystal frame of the ODF) and the
rotated tensors are averaged by broadcasting with weights proportional to the ODF values times the sin(Phi)
Jacobian of the Euler parametrization. This quadrature is deterministic (no seed needed) and converges faster
than random sampling for smooth ODFs. Its cost and memory however grow as ``1/resolution**3``, and evaluating
an ODF reconstructed from experimental data (``calcODF``) on a fine grid can be expensive; random sampling
remains the most generic approach. The same options are available on
:class:`~elasticipy.crystal_texture.MTEXTexture` itself, e.g. ``MTEXTexture(odf, method='quadrature',
resolution=5, degrees=True)``.

Random sampling
~~~~~~~~~~~~~~~
Sample of orientations can be drawn from all kind of textures. While a "random" sample from a single discrete texture
does not make any sense, it can be of great interest for fibres or composite textures.

For instance, a sample of 10 orientations can be drawn from the composite texture defined above as follows:

    >>> sample = t.sample(num=10, seed=123) # Seed here is used to ensure reproducibility
    >>> sample
    Orientation (10,) 1
    [[ 0.1157  0.5901  0.2194 -0.7683]
     [ 0.3954 -0.6714 -0.421   0.4644]
     [ 0.9571 -0.1986 -0.2022  0.0609]
     [ 0.0802 -0.7012  0.3947 -0.5883]
     [ 0.1952 -0.8854  0.3814  0.1802]
     [-0.4814  0.4494  0.097   0.7463]
     [ 0.3647 -0.2798 -0.1159 -0.8805]
     [ 0.3647 -0.2798 -0.1159 -0.8805]
     [ 0.3647 -0.2798 -0.1159 -0.8805]
     [ 0.3647 -0.2798 -0.1159 -0.8805]]

One may note that here, the 4 last orientations are the same. This is because it relates to the copper texture:

    >>> DiscreteTexture.copper().orientation
    Orientation (1,) 1
    [[ 0.3647 -0.2798 -0.1159 -0.8805]]

Plotting
~~~~~~~~
Pole figures can be drawn to evidence how each texture works. For instance, the (pure) Goss texture results in the
following pole figure:

.. plot::

    >>> from elasticipy.crystal_texture import DiscreteTexture

    >>> Goss = DiscreteTexture.Goss()
    >>> fig, ax = Goss.plot_as_pole_figure(uvw=[1,0,0], symmetrise=True)
    >>> fig.show()

Fibre textures can be drawn in a simular way. E.g.:

.. plot::

    >>> from elasticipy.crystal_texture import FibreTexture
    >>>
    >>> gamma = FibreTexture.gamma()
    >>> fig, ax = gamma.plot_as_pole_figure(uvw=[1,0,0], symmetrise=True)
    >>> fig.show()

Texture analysis with MTEX
~~~~~~~~~~~~~~~~~~~~~~~~~~
For the analysis of experimental textures (e.g. measured by EBSD), the
`Python port of MTEX <https://github.com/mtex-toolbox/pymtex>`_ (``pip install mtex``, requires Python >= 3.12)
is more adapted than Elasticipy: it can import EBSD data, compute measured pole figures, reconstruct an
Orientation Distribution Function (ODF) from them, and plot pole figures, ODF sections or fibre sections:

.. code-block:: python

    from mtex import loadEBSD, calcPoleFigure, calcODF, symmetry, Miller, degree

    cs = symmetry('m-3m')
    ebsd = loadEBSD('myfile.ctf', CS=cs)                        # import EBSD data
    pf = calcPoleFigure(ebsd, Miller(1, 0, 0, cs=cs))           # measured pole figure
    odf = calcODF(pf, halfwidth=5*degree, resolution=5*degree)  # ODF reconstructed from the data

Model textures can also be defined directly as ODFs with ``unimodalODF``, ``fibreODF``, ``uniformODF`` or
``BinghamODF``, and combined algebraically within MTEX, e.g. ``odf = 0.6 * odf1 + 0.4 * odf2``.

Once the ODF is defined in MTEX, it can be passed directly to Elasticipy to compute the texture-weighted
effective properties (see :ref:`mtex_odfs`):

.. code-block:: python

    from elasticipy.tensors.elasticity import StiffnessTensor

    C = StiffnessTensor.cubic(C11=186, C12=134, C44=77)  # Copper, mp-30
    C_voigt = C.Voigt_average(orientations=odf)
    C_reuss = C.Reuss_average(orientations=odf)
    C_hill = C.Hill_average(orientations=odf)

To control the accuracy and the reproducibility of the orientation sampling performed by Elasticipy, wrap the
ODF in a :class:`~elasticipy.crystal_texture.MTEXTexture` with the ``num_samples`` and ``seed`` arguments, e.g.
``C.Hill_average(orientations=MTEXTexture(odf, num_samples=50000, seed=42))``. A deterministic quadrature on a
grid of the fundamental zone is also possible; see :ref:`mtex_odfs` for a comparison of both approaches.
