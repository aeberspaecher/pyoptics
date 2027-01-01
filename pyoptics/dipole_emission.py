"""Light from an emitter inside a stack of thin films: why an OLED keeps most
of its light, and where it goes.

An excited molecule radiates like a small electric dipole. Near an
interface the reflected field acts back on it, so the stack decides both how
fast the dipole gives off its energy and where it goes. The field of the
dipole is a sum of plane and evanescent waves with the wave vector u k along
the films, k = 2 pi n_e/wavelength in the emitting film (Chance, Prock and
Silbey). Every u belongs to a channel:

- u < n_out/n_e: leaves into air (if the substrate lets it),
- up to n_substrate/n_e: trapped in the substrate by total reflection,
- up to 1: guided in the films,
- beyond, if the magnetic field lies in the films (p): surface plasmons of the
  metal and, for very large u, losses in the near field.

Results are powers relative to the same dipole in an unbounded medium of
the index n_e.

- `DipoleStack`: the emitting film between two stacks of films;
  `dissipation()` gives the power per u (its area is the Purcell factor),
  `channels()` its division, `intensity()` the radiation pattern and
  `efficiency()` the share of the excitations that leave as light.
- `ray_outcoupling()`: the estimate of ray optics,
  1 - sqrt(1 - (n_out/n_e)^2), about 1/(2 n_e^2).

The emitting film does not absorb. All other films may.

Lengths and wavelength in the same unit.

Notebook 204 (light from an OLED).

References
----------
R. R. Chance, A. Prock and R. Silbey, "Molecular fluorescence and energy
transfer near interfaces", Adv. Chem. Phys. 37, 1-65 (1978).

K. A. Neyts, "Simulation of light emission from thin-film microcavities",
J. Opt. Soc. Am. A 15, 962-971 (1998).

W. L. Barnes, "Fluorescence near interfaces: the role of photonic mode
density", J. Mod. Opt. 45, 661-699 (1998).

N. C. Greenham, R. H. Friend and D. D. C. Bradley, "Angular dependence of the
emission from a conjugated polymer light-emitting diode", Adv. Mater. 6,
491-494 (1994).

W. Bruetting, J. Frischeisen, T. D. Schmidt, B. J. Scholz and C. Mayr,
"Device efficiency of organic light-emitting diodes: progress by improved
light outcoupling", Phys. Status Solidi A 210, 44-65 (2013).
"""

import numpy as np

from .utils import keyword_options, trapezoid


__all__ = ["DipoleStack", "ray_outcoupling"]


def ray_outcoupling(n_emitter, n_out=1.0, mirror=True):
    """Share of the light of an isotropic emitter inside the escape cone.

    Parameters
    ----------
    n_emitter : number or array
    n_out : number, optional
    mirror : bool, optional
        A perfect mirror sends the other half to the same side.

    Returns
    -------
    number or array
        Without Fresnel losses and interference.
    """

    share = 1 - np.sqrt(1 - (n_out/np.asarray(n_emitter, dtype=float))**2)

    return share if mirror else 0.5*share


def _branch(z):
    """Square root with a positive imaginary part (waves that decay)."""

    s = np.sqrt(np.asarray(z, dtype=complex))

    return np.where(s.imag < 0, -s, s)


def _reflect_transmit(films, n_end, n_e, u, k0, pol):
    """Amplitude reflection seen from the emitting film and the power
    transmitted into the last medium relative to the power arriving.
    r_p belongs to the magnetic field."""

    n = np.array([n_e] + [f[0] for f in films] + [n_end], dtype=complex)
    d = [f[1] for f in films]
    q = [_branch(v**2 - (n_e*u)**2) for v in n]         # k_z/k0
    Y = q if pol == "s" else [qi/v**2 for qi, v in zip(q, n)]
    # matrix of the forward and backward waves, from the last interface to the first
    r = np.zeros(len(u), dtype=complex)
    t = np.ones(len(u), dtype=complex)
    for j in range(len(n) - 2, -1, -1):
        r01 = (Y[j] - Y[j + 1])/(Y[j] + Y[j + 1])
        t01 = 1 + r01
        phase = np.exp(1j*k0*q[j + 1]*d[j]) if j < len(d) else 1.0
        denominator = 1 + r01*r*phase**2
        t = t01*phase*t/denominator if j < len(d) else t01
        r = (r01 + r*phase**2)/denominator
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(np.real(Y[0]) > 0, np.real(Y[-1])/np.real(Y[0])*np.abs(t)**2, 0.0)

    return r, T


class DipoleStack:
    """Emitting dipoles in a film between two stacks.

    Parameters
    ----------
    n_emitter : number
        Index of the emitting film (real).
    above, below : sequences of (n, thickness)
        Films on the two sides, starting at the emitting film; complex index
        n + i kappa.
    n_above, n_below : numbers
        The media behind them, e.g. a glass substrate above and the metal cathode
        below (complex allowed).
    d_above, d_below : numbers
        Distance of the dipoles from the two boundaries of the emitting film.
    wavelength : number
        In vacuum.
    n_out : number, optional
        Medium outside of a thick substrate (the medium n_above): light in
        the substrate crosses one more surface to it, without interference.
    """

    @keyword_options
    def __init__(self, n_emitter, above, below, n_above, n_below, *, d_above, d_below, wavelength, n_out=1.0):
        if np.iscomplexobj(n_emitter) and np.imag(n_emitter) != 0:
            raise ValueError("the emitting film must not absorb")
        if np.real(n_above) > np.real(n_emitter):
            raise ValueError("the channels are sorted for a substrate with a lower index than the emitting film")
        self.n_emitter = float(np.real(n_emitter))
        self.above, self.below = [tuple(f) for f in above], [tuple(f) for f in below]
        self.n_above, self.n_below = n_above, n_below
        self.d_above, self.d_below = float(d_above), float(d_below)
        self.wavelength, self.n_out = float(wavelength), float(n_out)

    def _terms(self, u):
        """Power per du of the vertical dipole (p) and the horizontal one (p, s),
        complex (its real part counts), and the share that reaches the medium
        above (real u)."""

        u = np.asarray(u)
        k0, n = 2*np.pi/self.wavelength, self.n_emitter
        w = _branch(1 - u**2)                           # k_z/k in the emitting film
        up, dn = (np.exp(2j*k0*n*w*d) for d in (self.d_above, self.d_below))
        total, out = {}, {}
        for pol in "ps":
            r1, T = _reflect_transmit(self.above, self.n_above, n, u, k0, pol)
            r2, _ = _reflect_transmit(self.below, self.n_below, n, u, k0, pol)
            a, b = r1*up, r2*dn
            cavity = 1 - a*b
            T = np.where(np.real(u) < 1, T, 0.0)
            if pol == "p":
                total["v"] = 1.5*u**3/w*(1 + a)*(1 + b)/cavity
                total["hp"] = 0.75*u*w*(1 - a)*(1 - b)/cavity
                out["v"] = 0.75*u**3/np.abs(w)*np.abs((1 + b)/cavity)**2*T
                out["hp"] = 0.375*u*np.abs(w)*np.abs((1 - b)/cavity)**2*T
            else:
                total["hs"] = 0.75*u/w*(1 + a)*(1 + b)/cavity
                out["hs"] = 0.375*u/np.abs(w)*np.abs((1 + b)/cavity)**2*T

        return total, out

    @staticmethod
    def _mix(terms, horizontal):
        """Mean over the orientations, horizontal: share of the dipole
        moments in the plane of the films."""

        return (1 - horizontal)*terms["v"] + horizontal*(terms["hp"] + terms["hs"])

    def _surface(self, u):
        """Share of the light in the substrate that leaves through its outer
        surface, for the two polarizations: Fresnel's transmission with all later
        round trips between this surface and the films."""

        k0 = 2*np.pi/self.wavelength
        n_s, n_e = float(np.real(self.n_above)), self.n_emitter
        v = u*n_e/n_s                                   # the same wave seen from the substrate
        films = self.above[::-1] + [(n_e, self.d_above + self.d_below)] + self.below
        share = {}
        for pol in "ps":
            T = _reflect_transmit([], self.n_out, n_s, v, k0, pol)[1]
            R = np.abs(_reflect_transmit(films, self.n_below, n_s, v, k0, pol)[0])**2
            share[pol] = np.where(u*n_e < self.n_out, T/np.maximum(1 - (1 - T)*R, 1e-12), 0.0)

        return share

    def dissipation(self, u, horizontal=2/3):
        """Power given off per unit of u = k_parallel/(n_e k0), relative to the
        power in the unbounded medium.

        Parameters
        ----------
        u : array
            Above 0, not 1.
        horizontal : number, optional
            Share of the dipole moments that lie in the plane of the films: 2/3 for
            random orientation, 1 for flat molecules.

        Returns
        -------
        array
        """

        return np.real(self._mix(self._terms(np.asarray(u, dtype=float))[0], horizontal))

    def _evanescent(self, u1, u2, n, depth=0.05):
        """Power of the vertical and horizontal dipoles (p, s) between two u beyond the
        critical angle. The poles of the guided modes lie on or just above the real axis;
        the path of the integral passes below them, where the integrand is smooth."""

        t = (np.arange(n) + 0.5)/n*np.pi
        depth = min(depth, 0.25*(u2 - u1))
        u = 0.5*(u1 + u2) - 0.5*(u2 - u1)*np.cos(t) - 1j*depth*np.sin(t)**2
        du = (0.5*(u2 - u1)*np.sin(t) - 1j*depth*np.sin(2*t))*np.pi/n
        total = self._terms(u)[0]

        return {k: np.real(np.sum(v*du)) for k, v in total.items()}

    def channels(self, horizontal=2/3, u_max=20.0, n=2000, guided_to=1.0):
        """Where the power goes.

        Parameters
        ----------
        horizontal : number, optional
            See `dissipation()`.
        u_max : number, optional
            End of the integral (dipoles closer than wavelength/50 to a
            metal need more).
        n : int, optional
            Points per part of the integral.
        guided_to : number, optional
            u that divides the guided p modes from plasmons and near field.

        Returns
        -------
        dict
            "air", "substrate" (trapped there), "absorbed" (below the critical
            angle of the substrate, lost in the films and the metal), "guided",
            "plasmon" and their sum "total", the Purcell factor.
        """

        u_s = float(np.real(self.n_above))/self.n_emitter
        edges = sorted({0.0, min(self.n_out/self.n_emitter, u_s), u_s})
        u, w = [], []
        for u1, u2 in zip(edges[:-1], edges[1:]):       # dense at the ends, where the roots are
            t = (np.arange(n) + 0.5)/n*np.pi
            u.append(0.5*(u1 + u2) - 0.5*(u2 - u1)*np.cos(t))
            w.append(0.5*(u2 - u1)*np.sin(t)*np.pi/n)
        u, w = np.concatenate(u), np.concatenate(w)
        total, out = self._terms(u)
        P, S = (np.sum(np.real(self._mix(v, horizontal))*w) for v in (total, out))
        share = self._surface(u)
        air = np.sum(((1 - horizontal)*out["v"]*share["p"]
                      + horizontal*(out["hp"]*share["p"] + out["hs"]*share["s"]))*w)
        below = self._evanescent(u_s, guided_to, n) if guided_to > u_s else dict(v=0.0, hp=0.0, hs=0.0)
        beyond = self._evanescent(max(guided_to, u_s), u_max, 4*n)
        plasmon = (1 - horizontal)*beyond["v"] + horizontal*beyond["hp"]
        result = {"air": air, "substrate": S - air, "absorbed": P - S,
                  "guided": self._mix(below, horizontal) + horizontal*beyond["hs"], "plasmon": plasmon}
        result = {k: float(v) for k, v in result.items()}
        result["total"] = sum(result.values())

        return result

    def efficiency(self, horizontal=2/3, quantum_yield=1.0, **options):
        """Share of the excitations that end in each channel.

        The stack changes the radiative rate by the Purcell factor F, the rate of
        the losses inside the molecule stays. So q F/(1 - q + q F) of the excitations
        radiate (into any channel) for the quantum yield q of the free molecule.

        Parameters
        ----------
        horizontal : number, optional
        quantum_yield : number, optional
        **options
            Of `channels()`.

        Returns
        -------
        dict
            The channels and "nonradiative"; the sum is 1.
        """

        c = self.channels(horizontal, **options)
        rate = 1 - quantum_yield + quantum_yield*c.pop("total")
        out = {k: quantum_yield*v/rate for k, v in c.items()}
        out["nonradiative"] = (1 - quantum_yield)/rate

        return out

    def intensity(self, angles, horizontal=2/3, medium="air"):
        """Radiation pattern: power per solid angle, relative to the total
        power of the dipole in the unbounded medium.

        Parameters
        ----------
        angles : array
            In the air or the substrate [rad].
        horizontal : number, optional
        medium : {"air", "substrate"}, optional
            In the substrate the light before its outer surface.

        Returns
        -------
        array
            [1/sr]
        """

        angles = np.asarray(angles, dtype=float)
        n = self.n_out if medium == "air" else float(np.real(self.n_above))
        u = np.maximum(np.abs(np.sin(angles)), 1e-9)*n/self.n_emitter
        out = self._terms(u)[1]
        if medium == "air":
            share = self._surface(u)
            out = {"v": out["v"]*share["p"], "hp": out["hp"]*share["p"], "hs": out["hs"]*share["s"]}

        # dP = S du = I 2 pi sin(a) da
        return self._mix(out, horizontal)*(n/self.n_emitter)**2*np.cos(angles)/(2*np.pi*u)

    def far_field_power(self, horizontal=2/3, medium="air", n=2000):
        """Integral of `intensity()` over the half space: a check of
        `channels()`.

        Parameters
        ----------
        horizontal : number, optional
        medium : {"air", "substrate"}, optional
        n : int, optional

        Returns
        -------
        number
        """

        a = np.linspace(0, np.pi/2, n)[:-1]

        return trapezoid(self.intensity(a, horizontal, medium)*2*np.pi*np.sin(a), a)
