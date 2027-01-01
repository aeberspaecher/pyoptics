"""Light in turbid media such as skin, milk or fog: a Monte Carlo simulation
of photon packets in layers, and the diffusion approximation.

In tissue light is scattered every 0.05 to 0.1 mm and absorbed after
centimetres, so the field keeps no memory of its phase. What remains is
the transport of energy (radiative transfer) with four numbers per layer:

- mu_a, absorption coefficient, and mu_s, scattering coefficient: the
  probabilities per length of being absorbed and scattered,
- g, the mean cosine of the scattering angle (`mie.henyey_greenstein()` is
  the phase function; tissue has g = 0.8 to 0.95, mostly forward),
- n, the refractive index, for the Fresnel reflections at the boundaries.

After 1/(1 - g) scattering events the direction is forgotten. The reduced
scattering coefficient mu_s' = mu_s (1 - g) counts these, and for
mu_a << mu_s' and distances beyond 1/mu_s' light diffuses like heat, with the
effective attenuation mu_eff = sqrt(3 mu_a (mu_a + mu_s')).

- `Layer` and `monte_carlo()`: packets with a weight are launched as a narrow
  or wide beam, move by random steps, lose mu_a/mu_t of their weight at
  every collision, are deflected, reflected and refracted at the
  boundaries, and leave through the top or the bottom (Prahl; Wang, Jacques
  and Zheng, MCML). The result knows the reflectance and transmittance, where
  they leave, how far they travelled and how deep they came, and the fluence
  in the medium. All packets advance together in numpy arrays.
- `effective_attenuation()`, `boundary_parameter()`, `diffuse_reflectance()`
  and `total_reflectance()`: the diffusion approximation of a half space
  (dipole source, Farrell et al.).
- `HEMOGLOBIN`, `blood_absorption()` and `oxygen_saturation()`: what makes
  tissue red, and how a pulse oximeter reads the oxygen of the blood.

Lengths are in mm, coefficients in 1/mm, wavelengths in nm.

Notebook 317 (light in tissue).

References
----------
S. A. Prahl, M. Keijzer, S. L. Jacques and A. J. Welch, "A Monte Carlo model
of light propagation in tissue", SPIE Institute Series IS 5, 102-111
(1989).

L. Wang, S. L. Jacques and L. Zheng, "MCML - Monte Carlo modeling of light
transport in multi-layered tissues", Comput. Methods Programs Biomed. 47,
131-146 (1995).

T. J. Farrell, M. S. Patterson and B. Wilson, "A diffusion theory model of
spatially resolved, steady-state diffuse reflectance for the noninvasive
determination of tissue optical properties in vivo", Med. Phys. 19, 879-888
(1992).

A. Kienle and M. S. Patterson, "Improved solutions of the steady-state and
the time-resolved diffusion equations for reflectance from a semi-infinite
turbid medium", J. Opt. Soc. Am. A 14, 246-254 (1997).

R. C. Haskell et al., "Boundary conditions for the diffusion equation in
radiative transfer", J. Opt. Soc. Am. A 11, 2727-2741 (1994).

S. L. Jacques, "Optical properties of biological tissues: a review", Phys.
Med. Biol. 58, R37-R61 (2013).

S. Prahl, "Tabulated molar extinction coefficient for hemoglobin in water",
Oregon Medical Laser Center (1998), omlc.org/spectra/hemoglobin.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from .utils import check_unit, keyword_options


__all__ = ["Layer", "TissueResult", "monte_carlo", "scattering_cosines", "effective_attenuation",
           "boundary_parameter", "diffuse_reflectance", "total_reflectance", "HEMOGLOBIN", "HEMOGLOBIN_MASS",
           "blood_absorption", "tissue_scattering", "oxygen_saturation"]

#: Molar extinction coefficients of haemoglobin [1/(cm M)]: wavelength [nm],
#: oxygenated, deoxygenated (compiled by S. Prahl).
HEMOGLOBIN = np.array([
    [450, 62816, 103292], [500, 20932.8, 20862], [520, 24202.4, 31589.6], [532, 43876, 40584],
    [540, 53236, 46592], [560, 32613.2, 53788], [576, 55540, 40092], [580, 50104, 37020],
    [600, 3200, 14677.2], [620, 942, 6509.6], [632, 561.2, 4930.8], [650, 368, 3750.12],
    [660, 319.6, 3226.56], [680, 277.6, 2407.92], [700, 290, 1794.28], [720, 348, 1325.88],
    [750, 518, 1405.24], [780, 710, 1075.44], [800, 816, 761.72], [820, 916, 693.76],
    [850, 1058, 691.32], [880, 1154, 726.44], [900, 1198, 761.84], [940, 1214, 693.44],
    [980, 1128, 359.656], [1000, 1024, 206.784]])

#: Molar mass of haemoglobin [g/mol].
HEMOGLOBIN_MASS = 64500.0


@dataclass
class Layer:
    """A layer of a turbid medium.

    Attributes
    ----------
    mu_a, mu_s : numbers
        Absorption and scattering coefficient [1/mm].
    g : number, optional
        Mean cosine of the scattering angle.
    n : number, optional
        Refractive index.
    thickness : number, optional
        In mm; inf for a half space (the last layer only).
    """

    mu_a: float
    mu_s: float
    g: float = 0.9
    n: float = 1.37
    thickness: float = np.inf

    @property
    def mu_t(self):
        """Total attenuation coefficient mu_a + mu_s.

        Returns
        -------
        number
        """

        return self.mu_a + self.mu_s

    @property
    def reduced_scattering(self):
        """mu_s' = mu_s (1 - g).

        Returns
        -------
        number
        """

        return self.mu_s*(1 - self.g)


def scattering_cosines(g, size, rng):
    """Random cosines of the scattering angle after Henyey and Greenstein,
    from uniform numbers through the inverse of the distribution function.

    Parameters
    ----------
    g : number or array
    size : int
    rng : numpy.random.Generator

    Returns
    -------
    array (size,)
    """

    xi = rng.random(size)
    g = np.broadcast_to(np.asarray(g, dtype=float), xi.shape)
    small = np.abs(g) < 1e-6
    q = np.where(small, 1.0, g)
    c = (1 + q**2 - ((1 - q**2)/(1 - q + 2*q*xi))**2)/(2*q)

    return np.clip(np.where(small, 2*xi - 1, c), -1.0, 1.0)


def _deflect(u, cos_t, phi):
    """Directions u (3, N) turned by the polar angle and the azimuth phi."""

    sin_t = np.sqrt(np.maximum(0.0, 1 - cos_t**2))
    x, y, z = u
    s = np.sqrt(np.maximum(1 - z**2, 0.0))
    axial = s < 1e-6
    s = np.where(axial, 1.0, s)
    c, d = np.cos(phi), np.sin(phi)
    out = np.array([sin_t*(x*z*c - y*d)/s + x*cos_t,
                    sin_t*(y*z*c + x*d)/s + y*cos_t,
                    -sin_t*c*s + z*cos_t])
    sign = np.where(z >= 0, 1.0, -1.0)
    straight = np.array([sin_t*c, sin_t*d, sign*cos_t])
    out = np.where(axial, straight, out)

    return out/np.sqrt(np.sum(out**2, axis=0))


def _fresnel(n1, n2, c1):
    """Unpolarized reflectance and the cosine behind the surface."""

    s2 = (n1/n2)**2*(1 - c1**2)
    total = s2 >= 1
    c2 = np.sqrt(np.where(total, 0.0, 1 - s2))
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = (n1*c1 - n2*c2)/(n1*c1 + n2*c2)
        rp = (n1*c2 - n2*c1)/(n1*c2 + n2*c1)
    R = np.where(total, 1.0, 0.5*(rs**2 + rp**2))

    return np.where(np.isfinite(R), R, 1.0), c2


class TissueResult:
    """Result of `monte_carlo()`. All powers are fractions of the launched
    one.

    Parameters
    ----------
    layers : list of Layer
    specular : number
        Reflected by the surface before entering.
    absorbed : array (n_layers,)
    top, bottom : dict of arrays
        Every packet that left: "r" distance from the beam axis [mm], "weight",
        "path" geometrical path in the medium [mm], "depth" the deepest point
        reached [mm], "cosine" of the exit angle outside.
    z, r : arrays
        Edges of the bins of `deposit`.
    deposit : array (n_z, n_r)
        Absorbed fraction per bin.
    depth_deposit : array (n_z,)
        Absorbed fraction per bin of z, at any distance from the axis.

    Attributes
    ----------
    reflectance, transmittance : numbers
        Diffuse light out of the top and the bottom.
    """

    def __init__(self, layers, specular, absorbed, top, bottom, z, r, deposit, depth_deposit):
        self.layers, self.specular, self.absorbed = layers, specular, absorbed
        self.top, self.bottom = top, bottom
        self.reflectance, self.transmittance = top["weight"].sum(), bottom["weight"].sum()
        self.z, self.r, self.deposit, self.depth_deposit = z, r, deposit, depth_deposit

    def _mu_a(self):
        z = 0.5*(self.z[1:] + self.z[:-1])
        ends = np.cumsum([q.thickness for q in self.layers])

        return np.array([q.mu_a for q in self.layers])[np.minimum(np.searchsorted(ends, z), len(ends) - 1)]

    def fluence(self):
        """Fluence rate per launched watt [1/mm^2] in the bins (z, r): the
        absorbed power per volume over mu_a (NaN in layers without
        absorption).

        Returns
        -------
        array (n_z, n_r)
        """

        volume = np.pi*np.diff(self.r**2)*np.diff(self.z)[:, None]
        mu = self._mu_a()[:, None]

        return np.where(mu > 0, self.deposit/volume/np.where(mu > 0, mu, 1.0), np.nan)

    def fluence_depth(self):
        """Fluence rate against depth for a beam much wider than the spread
        of the light, in units of its irradiance.

        Returns
        -------
        array (n_z,)
        """

        mu = self._mu_a()

        return np.where(mu > 0, self.depth_deposit/np.diff(self.z)/np.where(mu > 0, mu, 1.0), np.nan)

    def radial(self, edges, side="top"):
        """Light leaving per area [1/mm^2] in rings about the beam.

        Parameters
        ----------
        edges : array
            Radii of the rings [mm].
        side : {"top", "bottom"}, optional

        Returns
        -------
        array (len(edges) - 1,)
        """

        e = self.top if side == "top" else self.bottom

        return np.histogram(e["r"], edges, weights=e["weight"])[0]/(np.pi*np.diff(np.asarray(edges, dtype=float)**2))

    def detected(self, r_min, r_max, side="top"):
        """The packets that leave in a ring: a dictionary like `top`.

        Parameters
        ----------
        r_min, r_max : numbers
            Radii of the ring [mm].
        side : {"top", "bottom"}, optional

        Returns
        -------
        dict of arrays
        """

        e = self.top if side == "top" else self.bottom
        ok = (e["r"] >= r_min) & (e["r"] < r_max)

        return {k: v[ok] for k, v in e.items()}


@keyword_options
def monte_carlo(layers, n_photons=20000, *, beam_radius=0.0, n_above=1.0, n_below=1.0, z_max=10.0, r_max=10.0,
                bins=(100, 100), weight_min=1e-3, survival=0.1, seed=0, max_steps=200000):
    """Monte Carlo simulation of light in plane layers.

    The light enters along +z at z = 0. Every packet moves by the optical
    distance -ln(random number), loses the fraction mu_a/mu_t of its weight and
    turns by a random angle. At a boundary it is reflected with the Fresnel
    probability. Packets with a weight below `weight_min` end, except for the
    share `survival`, which goes on with the weight divided by it (roulette), so that
    the energy is right on average.

    Parameters
    ----------
    layers : sequence of Layer
    n_photons : int, optional
    beam_radius : number, optional
        Radius of a uniform beam [mm] (0: a thin ray).
    n_above, n_below : numbers, optional
        Index outside the first and behind the last layer.
    z_max, r_max : numbers, optional
        Range of the absorption map [mm].
    bins : pair of int, optional
        Bins along z and r.
    weight_min, survival : numbers, optional
        Roulette.
    seed : int or numpy.random.Generator, optional
    max_steps : int, optional
        Safety limit; a warning tells if weight was left.

    Returns
    -------
    TissueResult
    """

    layers = list(layers)
    rng = np.random.default_rng(seed)
    mu_a, mu_s, g, n, d = (np.array([getattr(q, k) for q in layers], dtype=float)
                           for k in ("mu_a", "mu_s", "g", "n", "thickness"))
    mu_t = mu_a + mu_s
    if np.any(np.isinf(d[:-1])):
        raise ValueError("only the last layer can be a half space")
    if np.isinf(d[-1]) and mu_a[-1] == 0:
        raise ValueError("a half space without absorption keeps the light forever: give it a thickness or a mu_a")
    bounds = np.concatenate([[0.0], np.cumsum(d)])
    index = np.concatenate([[n_above], n, [n_below]])
    specular = ((n_above - n[0])/(n_above + n[0]))**2

    N = int(n_photons)
    pos = np.zeros((3, N))
    if beam_radius:
        rho, phi = beam_radius*np.sqrt(rng.random(N)), 2*np.pi*rng.random(N)
        pos[0], pos[1] = rho*np.cos(phi), rho*np.sin(phi)
    u = np.zeros((3, N))
    u[2] = 1.0
    w = np.full(N, (1 - specular)/N)
    w_min, w_launched = weight_min*(1 - specular)/N, 1 - specular
    layer = np.zeros(N, dtype=int)
    left = np.zeros(N)                  # what remains of the optical step
    path, deepest = np.zeros(N), np.zeros(N)
    z_edges, r_edges = np.linspace(0, z_max, bins[0] + 1), np.linspace(0, r_max, bins[1] + 1)
    deposit, depth_deposit = np.zeros(bins[0]*bins[1]), np.zeros(bins[0])
    absorbed = np.zeros(len(layers))
    out = {"top": [], "bottom": []}

    for _ in range(max_steps):
        if not len(w):
            break
        new = left <= 0
        left[new] = -np.log(1 - rng.random(np.count_nonzero(new)))
        mt = mu_t[layer]
        with np.errstate(divide="ignore", invalid="ignore"):
            free = np.where(mt > 0, left/np.where(mt > 0, mt, 1.0), np.inf)
            wall = np.where(u[2] > 0, bounds[layer + 1], bounds[layer])
            to_wall = np.where(u[2] != 0, (wall - pos[2])/np.where(u[2] != 0, u[2], 1.0), np.inf)
        to_wall = np.maximum(to_wall, 0.0)
        hit = free >= to_wall
        step = np.where(hit, to_wall, free)
        pos = pos + u*step
        path = path + step
        alive = np.ones(len(w), dtype=bool)

        k = np.flatnonzero(hit)
        if len(k):
            pos[2, k] = wall[k]
            left[k] = np.maximum(left[k] - to_wall[k]*mt[k], 1e-300)
            down = u[2, k] > 0
            l1 = layer[k]
            l2 = np.where(down, l1 + 1, l1 - 1)
            c1 = np.abs(u[2, k])
            n1, n2 = index[l1 + 1], index[l2 + 1]
            R, c2 = _fresnel(n1, n2, c1)
            back = rng.random(len(k)) < R
            deepest[k] = np.maximum(deepest[k], pos[2, k])
            u[2, k[back]] *= -1
            go = ~back
            kg = k[go]
            u[:2, kg] *= (n1/n2)[go]
            u[2, kg] = np.where(down[go], c2[go], -c2[go])
            leaves = (l2[go] < 0) | (l2[go] >= len(layers))
            stay = kg[~leaves]
            layer[stay] = l2[go][~leaves]
            for side, kk in (("top", kg[leaves & ~down[go]]), ("bottom", kg[leaves & down[go]])):
                if len(kk):
                    out[side].append(np.array([np.hypot(pos[0, kk], pos[1, kk]), w[kk], path[kk], deepest[kk],
                                               np.abs(u[2, kk])]))
                    alive[kk] = False

        k = np.flatnonzero(~hit)
        if len(k):
            left[k] = 0.0
            deepest[k] = np.maximum(deepest[k], pos[2, k])
            lk = layer[k]
            dw = w[k]*mu_a[lk]/mu_t[lk]
            w[k] -= dw
            absorbed += np.bincount(lk, dw, len(layers))
            iz = (pos[2, k]/z_max*bins[0]).astype(int)
            ir = (np.hypot(pos[0, k], pos[1, k])/r_max*bins[1]).astype(int)
            ok = iz < bins[0]
            depth_deposit += np.bincount(iz[ok], dw[ok], bins[0])
            ok &= ir < bins[1]
            deposit += np.bincount(iz[ok]*bins[1] + ir[ok], dw[ok], len(deposit))
            u[:, k] = _deflect(u[:, k], scattering_cosines(g[lk], len(k), rng), 2*np.pi*rng.random(len(k)))
            alive[k[w[k] <= 0]] = False         # (a layer that only absorbs)
            weak = k[(w[k] < w_min) & (w[k] > 0)]
            if len(weak):
                lucky = rng.random(len(weak)) < survival
                w[weak[lucky]] /= survival
                alive[weak[~lucky]] = False
        if not alive.all():
            pos, u = pos[:, alive], u[:, alive]
            w, layer, left, path, deepest = (v[alive] for v in (w, layer, left, path, deepest))
    else:
        warnings.warn("{:.1%} of the light was still on its way after {} steps".format(w.sum()/w_launched, max_steps),
                      stacklevel=2)

    def collect(rows):
        v = np.concatenate(rows, axis=1) if rows else np.zeros((5, 0))

        return dict(zip(("r", "weight", "path", "depth", "cosine"), v))

    return TissueResult(layers, specular, absorbed, collect(out["top"]), collect(out["bottom"]), z_edges, r_edges,
                        deposit.reshape(bins), depth_deposit)


# --- diffusion ------------------------------------------------------------------

def effective_attenuation(mu_a, mu_s_reduced):
    """mu_eff = sqrt(3 mu_a (mu_a + mu_s')): far from the source the
    fluence falls as exp(-mu_eff z).

    Parameters
    ----------
    mu_a, mu_s_reduced : numbers or arrays
        [1/mm]

    Returns
    -------
    number or array
    """

    return np.sqrt(3*np.asarray(mu_a)*(np.asarray(mu_a) + mu_s_reduced))


def boundary_parameter(n):
    """A = (1 + R)/(1 - R) for diffuse light inside a medium of the relative
    index n with the effective reflectance R of its surface (Haskell et al.):
    the fluence extrapolates to zero at the distance 2 A D outside of it.

    Parameters
    ----------
    n : number

    Returns
    -------
    number
    """

    a, b = _escape_weights(n)
    R_fluence, R_flux = 1 - 4*a, 1 - 2*b
    R = (R_fluence + R_flux)/(2 - R_fluence + R_flux)

    return (1 + R)/(1 - R)


def _escape_weights(n):
    """Shares of the fluence and of the flux at the surface that leave it: the
    integral over the radiance (Phi + 3 J cos)/(4 pi) times the
    Fresnel transmission."""

    x, w = np.polynomial.legendre.leggauss(200)
    c, w = 0.5*(x + 1), 0.5*w
    T = 1 - _fresnel(n, 1.0, c)[0]

    return 0.5*np.sum(w*T*c), 1.5*np.sum(w*T*c**2)


def diffuse_reflectance(r, mu_a, mu_s_reduced, n=1.37):
    """Light leaving a half space at the distance r from a thin beam, in the
    diffusion approximation: an isotropic source one transport length
    below the surface and its negative image above (Farrell et al. 1992),
    with the fluence and the flux at the surface both weighted with the
    Fresnel transmission of their radiance (Kienle and Patterson 1997).

    Parameters
    ----------
    r : array
        [mm]
    mu_a, mu_s_reduced : numbers
        [1/mm]
    n : number, optional
        Index of the medium relative to the outside.

    Returns
    -------
    array
        Power per area per launched watt [1/mm^2]. Good for r beyond one or two
        transport lengths 1/(mu_a + mu_s').
    """

    r = np.asarray(r, dtype=float)
    mu_t = mu_a + mu_s_reduced
    D, mu_eff, z0 = 1/(3*mu_t), effective_attenuation(mu_a, mu_s_reduced), 1/mu_t
    zb = 2*boundary_parameter(n)*D
    r1, r2 = np.hypot(z0, r), np.hypot(z0 + 2*zb, r)

    e1, e2 = np.exp(-mu_eff*r1)/r1, np.exp(-mu_eff*r2)/r2
    fluence = (e1 - e2)/(4*np.pi*D)
    flux = (z0*(mu_eff + 1/r1)*e1/r1 + (z0 + 2*zb)*(mu_eff + 1/r2)*e2/r2)/(4*np.pi)
    a, b = _escape_weights(n)

    return mu_s_reduced/mu_t*(a*fluence + b*flux)


def total_reflectance(mu_a, mu_s_reduced, n=1.37):
    """Diffuse reflectance of a half space in the diffusion approximation,
    the integral of `diffuse_reflectance()` over the surface. It depends only on
    the reduced albedo mu_s'/(mu_a + mu_s').

    Parameters
    ----------
    mu_a, mu_s_reduced : numbers or arrays
    n : number, optional

    Returns
    -------
    number or array
    """

    mu_t = np.asarray(mu_a) + mu_s_reduced
    D, mu_eff = 1/(3*mu_t), effective_attenuation(mu_a, mu_s_reduced)
    e1, e2 = np.exp(-mu_eff/mu_t), np.exp(-mu_eff*(1/mu_t + 4*boundary_parameter(n)*D))
    a, b = _escape_weights(n)

    return mu_s_reduced/mu_t*(a*(e1 - e2)/(2*mu_eff*D) + 0.5*b*(e1 + e2))


# --- blood ----------------------------------------------------------------------

def blood_absorption(wavelength, saturation=0.97, concentration=150.0):
    """Absorption coefficient of whole blood.

    Parameters
    ----------
    wavelength : number or array
        In nm, 450 to 1000; interpolated between the values of `HEMOGLOBIN`
        on a logarithmic scale.
    saturation : number, optional
        Share of the haemoglobin that carries oxygen.
    concentration : number, optional
        Haemoglobin [g/l].

    Returns
    -------
    number or array
        mu_a [1/mm]. Tissue has a few per cent of blood: multiply by its volume
        fraction.
    """

    check_unit(wavelength, 449.9, 1000.1, "the wavelength is in nm, between 450 and 1000")
    wl, oxy, deoxy = HEMOGLOBIN.T
    e1, e2 = (np.exp(np.interp(wavelength, wl, np.log(v))) for v in (oxy, deoxy))

    return 0.1*np.log(10)*concentration/HEMOGLOBIN_MASS*(saturation*e1 + (1 - saturation)*e2)


def tissue_scattering(wavelength, a=4.6, b=1.4):
    """Reduced scattering coefficient a (wavelength/500 nm)^-b [1/mm]; the default is
    the mean of skin in the review of Jacques (2013).

    Parameters
    ----------
    wavelength : number or array
        In nm.
    a : number, optional
        mu_s' at 500 nm [1/mm].
    b : number, optional
        Scattering power.

    Returns
    -------
    number or array
    """

    return a*(np.asarray(wavelength, dtype=float)/500.0)**(-b)


def oxygen_saturation(ratio, wavelengths=(660.0, 940.0), path_ratio=1.0):
    """Oxygen saturation of arterial blood from the ratio of ratios of a pulse
    oximeter.

    The pulse changes the blood in the light path. With the relative
    pulsation AC/DC at the two wavelengths, R = (AC/DC)_1/(AC/DC)_2 is the
    ratio of the two blood absorptions, times the ratio of the path lengths
    in the tissue.

    Parameters
    ----------
    ratio : number or array
        R
    wavelengths : pair of numbers, optional
        In nm.
    path_ratio : number, optional
        Mean path length at the first over that at the second wavelength (1:
        Beer and Lambert without scattering).

    Returns
    -------
    number or array
    """

    (o1, d1), (o2, d2) = ((blood_absorption(w, 1.0), blood_absorption(w, 0.0)) for w in wavelengths)
    q = np.asarray(ratio)/path_ratio

    return (d1 - q*d2)/((d1 - o1) - q*(d2 - o2))
