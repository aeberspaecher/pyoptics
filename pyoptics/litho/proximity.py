"""Proximity (shadow) printing in a mask aligner, and Talbot lithography.

A mask aligner prints a mask 1:1, without a lens: the mask is held a small
gap g above the resist (proximity printing) or pressed onto it (contact
printing) and lit by a nearly collimated beam. What reaches the resist is
the field of the mask propagated over the gap, Fresnel diffraction. Its
scale is sqrt(lambda*g): at 365 nm and a 20 um gap, 2.7 um. A feature much
wider prints as a sharp shadow with ringing at the edges; a feature of that
size is blurred, and the smallest printable width is usually written ::

    w_min = k*sqrt(lambda*(g + d/2)),

with the resist thickness d and k between about 1 and 2 depending on the
process (k = 1.5 for the half pitch of a grating, the classic
"2b = 3*sqrt(lambda*(s + d/2))" of the textbooks).

Model (scalar, thin Kirchhoff mask)
-----------------------------------
The mask is a complex transmission t(x, y) on a uniform grid; it is
periodic with the window (an isolated feature needs a window wide enough
for its diffraction pattern). A plane wave of direction sines (s_x, s_y)
above the mask leaves it as t(x, y) exp(i k (s_x x + s_y y)). Its angular
spectrum is propagated exactly over the gap (index n_gap) ::

    E(x, y; s) = IFFT[ T(f) exp(i k_z(f + s/lambda) g) ],
    k_z(f) = sqrt((2 pi n/lambda)**2 - (2 pi f_x)**2 - (2 pi f_y)**2),

evanescent orders included, and the carrier exp(i k s.x) is dropped (it
does not change the intensity). Optionally the field goes on a depth d into
the resist (index n_resist, tangential frequencies conserved, interface
reflections neglected). The illumination is a set of incoherent directions
with weights (`Source`): ::

    I(x, y) = sum_s w_s |E(x, y; s)|**2,    sum_s w_s = 1,

normalized so that the clear field is 1. In the paraxial limit a tilt
shifts the coherent image by g*s_x (`shadow_shift`), and a finite source
smears it with the source's angular shape scaled by the gap: the angles
smooth the Fresnel ringing and cost resolution. Shaping the angular
spectrum with exchangeable filter plates in the Fourier plane of a
microlens (fly's eye) integrator is the mask aligner's source optimization.

Talbot lithography
------------------
A periodic mask images itself without a lens at the Talbot distance,
2 p**2/lambda in the paraxial approximation; for a grating with only the
orders 0 and +-1 the exact period in z is lambda/(1 - sqrt(1 - (lambda/p)**2))
(`talbot_length`). The depth of field of one self-image is a small fraction
of that. Displacement Talbot lithography moves the wafer through an integer
number of Talbot periods during the exposure (`displacement_talbot_image`):
the cross terms between orders of different k_z average out, and only the
interference of orders with the same k_z remains. The print no longer
depends on the gap, and a line grating prints at half its period (the +1st
and -1st orders), a square array of holes at 1/sqrt(2) of its period.

Mask correction
---------------
`optimize_mask` corrects a mask for a given gap and source by gradient
descent on a pixel map with a sigmoid resist (the lensless cousin of
inverse lithography): binary (chrome on glass), with 0 and pi openings
(`levels="alternating"`, chrome, clear and shifted) or as a phase-only
mask (`levels="phase"`, a Fresnel hologram that forms the pattern at the
gap; `fresnel_hologram` computes a starting phase by Gerchberg-Saxton).

Lengths in any one unit (micrometres in the notebooks), angles of the
source in degrees.

References
----------
H. J. Levinson, *Principles of Lithography*, 4th ed., SPIE Press (2019),
ch. 5 (contact and proximity printing).

L. F. Thompson, C. G. Willson and M. J. Bowden (eds.), *Introduction to
Microlithography*, 2nd ed., ACS (1994).

R. Voelkel, U. Vogler, A. Bich, P. Pernet, K. J. Weible, M. Hornung,
R. Zoberbier, E. Cullmann, L. Stuerzebecher, T. Harzendorf and U. D.
Zeitner, "Advanced mask aligner lithography: new illumination system",
Opt. Express 18, 20968-20978 (2010).

H. H. Solak, C. Dais and F. Clube, "Displacement Talbot lithography: a new
method for high-resolution patterning of large areas", Opt. Express 19,
10686-10691 (2011).
"""

import numpy as np
from scipy import optimize as _optimize
from scipy.special import expit as _expit


__all__ = ["Source", "proximity_field", "proximity_image", "displacement_talbot_image",
           "talbot_length", "fresnel_scale", "shadow_shift", "optimize_mask",
           "quantize_phase", "fresnel_hologram", "MaskResult"]


# ---------------------------------------------------------------------------
# illumination
# ---------------------------------------------------------------------------

class Source:
    """Angular spectrum of the illumination: incoherent plane waves.

    Parameters
    ----------
    sx, sy : array_like
        Direction sines of the plane waves above the mask (in air).
    weights : array_like, optional
        Relative weights, normalized to a sum of 1 (default equal).
    """

    def __init__(self, sx, sy, weights=None):
        self.sx = np.atleast_1d(np.asarray(sx, dtype=float))
        self.sy = np.atleast_1d(np.asarray(sy, dtype=float))
        if self.sx.shape != self.sy.shape:
            raise ValueError("sx and sy must have the same shape")
        w = np.ones_like(self.sx) if weights is None else np.atleast_1d(np.asarray(weights, dtype=float))
        if w.shape != self.sx.shape or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative, with a positive sum, one per direction")
        self.weights = w/w.sum()

    def __len__(self):
        return self.sx.size

    @classmethod
    def coherent(cls, angle_x=0.0, angle_y=0.0):
        """One plane wave, tilted by the given angles (degrees) about y and x.

        Parameters
        ----------
        angle_x, angle_y : float
            Angles of the direction sines, s = sin(angle).

        Returns
        -------
        Source
        """
        return cls(np.sin(np.radians(angle_x)), np.sin(np.radians(angle_y)))

    @classmethod
    def from_shape(cls, shape, half_angle, n=15, inner_angle=0.0, arm_width=None,
                   arm_angle=15.0, rotation=0.0):
        """A filter plate: a uniform angular spectrum of a given shape.

        The directions are sampled on a square grid of n x n points over
        angles from -half_angle to half_angle (the angles are those of the
        direction sines, s = sin(angle)); the points inside the shape are kept
        with equal weights.

        Parameters
        ----------
        shape : str or callable
            "disk" (circular, a radius of half_angle), "annulus" (between
            inner_angle and half_angle), "square", "cross" (two bars of full
            width arm_width along x and y), "maltese" (four arms that open by
            +-arm_angle about the x and y axes, narrow at the centre, inside
            the disk); or a callable f(theta_x, theta_y) of the angles in
            degrees that returns weights (any other filter plate).
        half_angle : float
            Largest angle in degrees.
        n : int
            Grid points per direction (odd keeps the normal direction).
        inner_angle : float
            Inner angle of the annulus in degrees.
        arm_width : float, optional
            Full width of the cross's arms in degrees (default half_angle/3).
        arm_angle : float
            Half opening angle of the Maltese cross's arms in degrees.
        rotation : float
            Rotation of the shape about the axis in degrees (e.g. 45 for a
            diagonal cross).

        Returns
        -------
        Source
        """
        if half_angle <= 0:
            return cls.coherent()
        t = np.linspace(-half_angle, half_angle, n)
        TX, TY = np.meshgrid(t, t)
        c, s = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        U, V = c*TX + s*TY, -s*TX + c*TY      # coordinates in the frame of the shape
        R = np.hypot(U, V)
        eps = 1e-9*half_angle
        if callable(shape):
            W = np.asarray(shape(TX, TY), dtype=float)*np.ones_like(TX)
        elif shape == "disk":
            W = (R <= half_angle + eps).astype(float)
        elif shape == "annulus":
            W = ((R <= half_angle + eps) & (R >= inner_angle - eps)).astype(float)
        elif shape == "square":
            W = ((np.abs(U) <= half_angle + eps) & (np.abs(V) <= half_angle + eps)).astype(float)
        elif shape == "cross":
            w = half_angle/3 if arm_width is None else arm_width
            inside = (np.abs(U) <= half_angle + eps) & (np.abs(V) <= half_angle + eps)
            W = (inside & (np.minimum(np.abs(U), np.abs(V)) <= w/2 + eps)).astype(float)
        elif shape == "maltese":
            tan = np.tan(np.radians(arm_angle))
            W = ((R <= half_angle + eps)
                 & (np.minimum(np.abs(U), np.abs(V)) <= tan*np.maximum(np.abs(U), np.abs(V)) + eps)).astype(float)
        else:
            raise ValueError(f"unknown source shape {shape!r}")
        keep = W > 0
        if not keep.any():
            raise ValueError("the source shape contains no grid point; raise n")
        return cls(np.sin(np.radians(TX[keep])), np.sin(np.radians(TY[keep])), W[keep])

    @property
    def angles(self):
        """Angles (degrees) of the directions.

        Returns
        -------
        (ndarray, ndarray)
            theta_x = arcsin(s_x) and theta_y = arcsin(s_y).
        """
        return np.degrees(np.arcsin(self.sx)), np.degrees(np.arcsin(self.sy))

    @property
    def half_angle(self):
        """Largest angle of a direction to the axis.

        Returns
        -------
        float
            The angle in degrees.
        """
        return float(np.degrees(np.arcsin(np.min([1.0, np.max(np.hypot(self.sx, self.sy))]))))

    def rms_angle(self):
        """Weighted rms angle to the axis in degrees (per two axes together).

        Returns
        -------
        float
        """
        return float(np.degrees(np.sqrt(np.sum(self.weights*(self.sx**2 + self.sy**2)))))


# ---------------------------------------------------------------------------
# propagation over the gap
# ---------------------------------------------------------------------------

def _grid_frequencies(mask, x, y):
    x = np.asarray(x, dtype=float)
    dx = x[1] - x[0]
    if mask.ndim == 1:
        if mask.shape[0] != x.size:
            raise ValueError("a 1D mask needs one value per x")
        return np.fft.fftfreq(x.size, dx), None
    if y is None:
        raise ValueError("a 2D mask needs y")
    y = np.asarray(y, dtype=float)
    if mask.shape != (y.size, x.size):
        raise ValueError("a 2D mask has the shape (len(y), len(x))")
    FX, FY = np.meshgrid(np.fft.fftfreq(x.size, dx), np.fft.fftfreq(y.size, y[1] - y[0]))
    return FX, FY


def _kz(fx, fy, wavelength, n):
    """Longitudinal wave number, evanescent waves with positive imaginary part."""
    q = (n/wavelength)**2 - fx**2 - fy**2
    return 2*np.pi*np.sqrt(np.asarray(q, dtype=complex))


def _transfer(FX, FY, sx, sy, gap, wavelength, n_gap, depth, n_resist):
    """Transfer function of the gap (and resist) for one illumination direction."""
    fx = FX + sx/wavelength
    fy = sy/wavelength if FY is None else FY + sy/wavelength
    H = np.exp(1j*_kz(fx, fy, wavelength, n_gap)*gap)
    if depth:
        H = H*np.exp(1j*_kz(fx, fy, wavelength, n_resist)*depth)
    return H


def _fft(a):
    return np.fft.fft(a) if a.ndim == 1 else np.fft.fft2(a)


def _ifft(a):
    return np.fft.ifft(a) if a.ndim == 1 else np.fft.ifft2(a)


def proximity_field(mask, x, gap, wavelength, y=None, direction=(0.0, 0.0), n_gap=1.0,
                    depth=0.0, n_resist=1.0):
    """Complex field of a mask after a gap, for one plane wave.

    Parameters
    ----------
    mask : ndarray
        Complex transmission, shape (nx,) for a mask invariant along y or
        (ny, nx); periodic with the window.
    x : ndarray
        Uniform x coordinates of the mask.
    gap : float
        Distance from the mask to the resist surface.
    wavelength : float
        Vacuum wavelength (same unit as x).
    y : ndarray, optional
        Uniform y coordinates of a 2D mask.
    direction : (float, float)
        Direction sines (s_x, s_y) of the plane wave above the mask.
    n_gap : float
        Index of the gap (1 for air).
    depth : float
        Depth into the resist below its surface.
    n_resist : float
        Index of the resist (used with depth).

    Returns
    -------
    ndarray
        The field without the carrier exp(i k s.x), same shape as the mask;
        a clear mask gives a field of modulus 1.
    """
    mask = np.asarray(mask, dtype=complex)
    FX, FY = _grid_frequencies(mask, x, y)
    H = _transfer(FX, FY, direction[0], direction[1], gap, wavelength, n_gap, depth, n_resist)
    return _ifft(_fft(mask)*H)


def proximity_image(mask, x, gap, wavelength, y=None, source=None, n_gap=1.0, depth=0.0,
                    n_resist=1.0):
    """Intensity printed by a mask at a proximity gap, partially coherent.

    Parameters
    ----------
    mask : ndarray
        Complex transmission, shape (nx,) or (ny, nx), periodic with the window.
    x : ndarray
        Uniform x coordinates.
    gap : float or array_like
        Gap (or gaps) between mask and resist; 0 is contact.
    wavelength : float
        Vacuum wavelength.
    y : ndarray, optional
        Uniform y coordinates of a 2D mask.
    source : Source, optional
        Illumination directions and weights (default one normal plane wave).
    n_gap : float
        Index of the gap.
    depth : float
        Depth into the resist.
    n_resist : float
        Index of the resist.

    Returns
    -------
    ndarray
        Intensity relative to the clear field, the shape of the mask, or
        (len(gap),) + mask.shape for several gaps.
    """
    mask = np.asarray(mask, dtype=complex)
    source = Source.coherent() if source is None else source
    gaps = np.atleast_1d(np.asarray(gap, dtype=float))
    FX, FY = _grid_frequencies(mask, x, y)
    T = _fft(mask)
    out = np.zeros((gaps.size,) + mask.shape)
    for sx, sy, w in zip(source.sx, source.sy, source.weights):
        fx = FX + sx/wavelength
        fy = sy/wavelength if FY is None else FY + sy/wavelength
        kz = _kz(fx, fy, wavelength, n_gap)
        TH = T*_transfer(FX, FY, sx, sy, 0.0, wavelength, n_gap, depth, n_resist)
        for i, g in enumerate(gaps):
            E = _ifft(TH*np.exp(1j*kz*g))
            out[i] += w*(E.real**2 + E.imag**2)
    return out if np.ndim(gap) else out[0]


def displacement_talbot_image(mask, x, gap, wavelength, displacement, y=None, source=None,
                              n_steps=64, n_gap=1.0, depth=0.0, n_resist=1.0):
    """Dose of a displacement Talbot exposure: the image averaged over gaps.

    The wafer moves uniformly from gap to gap + displacement during the
    exposure. A displacement of an integer number of Talbot lengths
    (`talbot_length`) makes the print independent of the starting gap for a
    grating with the orders 0 and +-1 only; for more orders it averages
    their beats out approximately.

    Parameters
    ----------
    mask : ndarray
        Complex transmission (periodic with the window).
    x : ndarray
        Uniform x coordinates.
    gap : float
        Gap at the start of the exposure.
    wavelength : float
        Vacuum wavelength.
    displacement : float
        Distance moved during the exposure.
    y : ndarray, optional
        Uniform y coordinates of a 2D mask.
    source : Source, optional
        Illumination (default normal incidence).
    n_steps : int
        Gaps averaged (midpoint rule over the displacement).
    n_gap, depth, n_resist : float
        As in `proximity_image`.

    Returns
    -------
    ndarray
        The averaged intensity relative to the clear field.
    """
    gaps = gap + (np.arange(n_steps) + 0.5)/n_steps*displacement
    return proximity_image(mask, x, gaps, wavelength, y=y, source=source, n_gap=n_gap,
                           depth=depth, n_resist=n_resist).mean(axis=0)


def talbot_length(period, wavelength, n=1.0, paraxial=False):
    """Period in z of the image behind a grating (Talbot length).

    Parameters
    ----------
    period : float
        Grating period.
    wavelength : float
        Vacuum wavelength.
    n : float
        Index of the medium behind the grating.
    paraxial : bool
        True for Rayleigh's 2 p**2 n/lambda; False (default) for the exact
        period of the orders 0 and +-1, lambda_n/(1 - sqrt(1 - (lambda_n/p)**2))
        with lambda_n = lambda/n, which is the period of a grating with
        only these orders (period < 2 lambda_n).

    Returns
    -------
    float
    """
    lam = wavelength/n
    if paraxial:
        return 2*period**2/lam
    if period <= lam:
        raise ValueError("no first order propagates: the period is shorter than the wavelength")
    return lam/(1 - np.sqrt(1 - (lam/period)**2))


def fresnel_scale(gap, wavelength, n=1.0):
    """The length scale sqrt(lambda*g/n) of Fresnel diffraction behind a mask.

    Parameters
    ----------
    gap : float or ndarray
        Gap.
    wavelength : float
        Vacuum wavelength.
    n : float
        Index of the gap.

    Returns
    -------
    float or ndarray
    """
    return np.sqrt(wavelength*np.asarray(gap)/n)


def shadow_shift(gap, angle, n_gap=1.0):
    """Lateral walk of the shadow for a plane wave tilted by an angle.

    Parameters
    ----------
    gap : float or ndarray
        Gap.
    angle : float or ndarray
        Angle of incidence above the mask, in degrees.
    n_gap : float
        Index of the gap.

    Returns
    -------
    float or ndarray
        gap*tan(theta_gap), theta_gap the angle in the gap.
    """
    s = np.sin(np.radians(angle))/n_gap
    return np.asarray(gap)*s/np.sqrt(1 - s**2)


def quantize_phase(phase, levels):
    """Round a phase map to equally spaced levels.

    Parameters
    ----------
    phase : ndarray
        Phase in radians.
    levels : int
        Number of phase levels over 2 pi (2 for 0 and pi).

    Returns
    -------
    ndarray
        The phase rounded to multiples of 2 pi/levels, in [0, 2 pi).
    """
    step = 2*np.pi/levels
    return np.mod(np.round(np.asarray(phase)/step)*step, 2*np.pi)


# ---------------------------------------------------------------------------
# mask correction
# ---------------------------------------------------------------------------

class MaskResult:
    """Result of `optimize_mask`.

    Parameters
    ----------
    mask, mask_continuous, parameters, loss
        As the attributes.

    Attributes
    ----------
    mask : ndarray
        The final mask, rounded to the allowed levels (0/1, -1/0/1, or
        exp(i phase) for a phase mask).
    mask_continuous : ndarray
        The relaxed mask of the optimizer.
    parameters : ndarray
        The optimizer's variables.
    loss : list of float
        Loss per iteration.
    """

    def __init__(self, mask, mask_continuous, parameters, loss):
        self.mask = mask
        self.mask_continuous = mask_continuous
        self.parameters = parameters
        self.loss = loss


def _mask_from_parameters(theta, levels, beta):
    if levels == "binary":
        t = _expit(beta*theta)
        return t.astype(complex), beta*t*(1 - t)
    if levels == "alternating":
        t = np.tanh(beta*theta)
        return t.astype(complex), beta*(1 - t**2)
    if levels == "phase":
        t = np.exp(1j*theta)
        return t, None
    raise ValueError("levels is 'binary', 'alternating' or 'phase'")


def _round_mask(t, levels):
    if levels == "binary":
        return (t.real > 0.5).astype(complex)
    if levels == "alternating":
        return np.where(t.real > 0.5, 1.0, np.where(t.real < -0.5, -1.0, 0.0)).astype(complex)
    return t


def _loss_and_gradient(theta, shape, target, weight, H_sets, ws, levels, beta, threshold, steepness,
                       K=None, gray=0.0, aperture=None):
    """Loss averaged over the gaps (one set of transfer functions per gap) and its gradient.

    K is the transfer function of a blur applied to the variables before the
    sigmoid (None for none); it is real and even, so the adjoint is itself.
    gray weighs a penalty on transmissions between the levels, the mean of
    4 t (1 - t) (binary) or 4 t**2 (1 - t**2) (alternating). aperture (0 or
    1 per pixel) multiplies the transmission.
    """
    theta = theta.reshape(shape)
    u = theta if K is None else _ifft(_fft(theta)*K).real
    t, dt = _mask_from_parameters(u, levels, beta)
    if aperture is not None:
        t = t*aperture
        dt = None if dt is None else dt*aperture
    T = _fft(t)
    norm = weight.sum()*len(H_sets)
    loss = 0.0
    G = np.zeros(shape, dtype=complex)
    for Hs in H_sets:
        Es = [_ifft(T*H) for H in Hs]
        I = sum(w*(E.real**2 + E.imag**2) for E, w in zip(Es, ws))
        R = _expit(steepness*(I - threshold))
        diff = R - target
        loss += np.sum(weight*diff**2)/norm
        g = 2*weight*diff*steepness*R*(1 - R)/norm          # dL/dI
        for E, H, w in zip(Es, Hs, ws):
            G += 2*w*_ifft(np.conj(H)*_fft(g*E))
    if levels == "phase":
        grad = -np.imag(np.conj(G)*t)
    else:
        grad = G.real*dt
        if gray:
            tr = t.real
            if levels == "binary":
                loss += gray*np.mean(4*tr*(1 - tr))
                grad = grad + gray*4*(1 - 2*tr)*dt/tr.size
            else:
                loss += gray*np.mean(4*tr**2*(1 - tr**2))
                grad = grad + gray*(8*tr - 16*tr**3)*dt/tr.size
    if K is not None:
        grad = _ifft(_fft(grad)*K).real
    return loss, grad.ravel()


def optimize_mask(target, x, gap, wavelength, y=None, source=None, levels="binary",
                  threshold=0.3, steepness=30.0, beta=4.0, initial=None, weight=None,
                  feature_size=None, gray=0.0, aperture=None, n_iter=200, n_stages=3, n_gap=1.0,
                  depth=0.0, n_resist=1.0):
    """Correct a mask for a proximity gap by gradient descent on its pixels.

    Minimizes the mean squared difference (over the pixels and the gaps)
    between a sigmoid resist,
    R = 1/(1 + exp(-steepness*(I - threshold))), and the target pattern
    (1 where the resist is to be exposed) with L-BFGS-B and the analytic
    gradient of the partially coherent image.

    Parameters
    ----------
    target : ndarray
        Target pattern, 0 or 1, shape (nx,) or (ny, nx).
    x : ndarray
        Uniform x coordinates.
    gap : float or array_like
        Proximity gap; for several gaps the loss is their mean, a
        correction that holds over a range of gaps.
    wavelength : float
        Vacuum wavelength.
    y : ndarray, optional
        Uniform y coordinates of a 2D pattern.
    source : Source, optional
        Illumination (default normal incidence).
    levels : str
        "binary" (transmission 0 or 1), "alternating" (-1, 0 or 1: chrome,
        clear and pi-shifted openings) or "phase" (exp(i phi), a phase-only
        Fresnel hologram).
    threshold : float
        Resist threshold relative to the clear field.
    steepness : float
        Slope of the sigmoid resist.
    beta : float
        Steepness of the sigmoid (tanh) that maps the variables to a binary
        (alternating) transmission, in the first stage.
    initial : ndarray, optional
        Starting mask (transmission); default the target (binary,
        alternating) or the target's back-propagated phase (phase).
    weight : ndarray, optional
        Weights of the pixels in the loss (default 1).
    feature_size : float, optional
        Rms width of a Gaussian blur of the variables before they are mapped
        to the transmission (binary and alternating masks): it suppresses
        mask features much smaller than this, for a mask that can be
        written. Default None (pixels are free).
    gray : float
        Weight of a penalty on grey transmissions, raised from 0 in the
        first stage to this value in the last (binary and alternating
        masks); without it a correction over a range of gaps may rely on
        grey levels that rounding destroys.
    aperture : ndarray, optional
        0 or 1 per pixel: where the mask may transmit at all (chrome
        elsewhere), for instance the area of a hologram. Default everywhere.
    n_iter : int
        Largest number of L-BFGS-B iterations, over all stages.
    n_stages : int
        Stages of continuation for binary and alternating masks: the
        steepness beta doubles from stage to stage, so that the relaxed mask
        approaches its levels and rounding changes the print little.
    n_gap, depth, n_resist : float
        As in `proximity_image`.

    Returns
    -------
    MaskResult
    """
    target = np.asarray(target, dtype=float)
    source = Source.coherent() if source is None else source
    weight = np.ones_like(target) if weight is None else np.asarray(weight, dtype=float)
    aperture = None if aperture is None else np.asarray(aperture, dtype=float)
    FX, FY = _grid_frequencies(target, x, y)
    gaps = np.atleast_1d(np.asarray(gap, dtype=float))
    H_sets = [[_transfer(FX, FY, sx, sy, g, wavelength, n_gap, depth, n_resist)
               for sx, sy in zip(source.sx, source.sy)] for g in gaps]
    ws = list(source.weights)
    if levels == "phase":
        if initial is None:
            # back-propagate the target amplitude over the gap: a Fresnel hologram
            H = _transfer(FX, FY, 0.0, 0.0, gaps.mean(), wavelength, n_gap, depth, n_resist)
            back = _ifft(_fft(np.sqrt(target))*np.conj(H)*(np.abs(H) > 0.5))
            theta0 = np.angle(back)
        else:
            theta0 = np.angle(initial)
    else:
        t0 = target if initial is None else np.real(np.asarray(initial))
        if levels == "binary":
            t0 = np.clip(t0, 0.1, 0.9)
            theta0 = np.log(t0/(1 - t0))/beta
        elif levels == "alternating":
            t0 = np.clip(t0, -0.9, 0.9)
            theta0 = np.arctanh(t0)/beta
        else:
            raise ValueError("levels is 'binary', 'alternating' or 'phase'")
    K = None
    if feature_size and levels != "phase":
        K = np.exp(-2*np.pi**2*feature_size**2*(FX**2 + (0.0 if FY is None else FY**2)))
    history = []
    theta = theta0.ravel()
    # continuation: the sigmoid steepens stage by stage, pushing a binary or
    # alternating mask towards its levels (one stage for a phase mask)
    betas = [beta] if levels == "phase" else [beta*2**k for k in range(n_stages)]
    for k, b in enumerate(betas):
        gw = gray*k/(len(betas) - 1) if len(betas) > 1 else 0.0

        def fun(th, b=b, gw=gw):
            loss, grad = _loss_and_gradient(th, target.shape, target, weight, H_sets, ws, levels,
                                            b, threshold, steepness, K, gw, aperture)
            history.append(loss)
            return loss, grad

        res = _optimize.minimize(fun, theta, jac=True, method="L-BFGS-B",
                                 options={"maxiter": max(1, n_iter//len(betas)), "ftol": 1e-15,
                                          "gtol": 1e-12})
        theta = res.x
    beta = betas[-1]
    theta = res.x.reshape(target.shape)
    u = theta if K is None else _ifft(_fft(theta)*K).real
    t, _ = _mask_from_parameters(u, levels, beta)
    if aperture is not None:
        t = t*aperture
    return MaskResult(_round_mask(t, levels), t, theta, history)


def fresnel_hologram(target, x, gap, wavelength, y=None, aperture=None, n_iter=100, n_gap=1.0,
                     rng=None):
    """Phase-only mask that forms an intensity pattern at a gap (Gerchberg-Saxton).

    Iterates between the mask plane, where the transmission is exp(i phi)
    inside the aperture and 0 outside, and the plane at the gap, where the
    amplitude is set to sqrt(target) (scaled to the power that passes the
    aperture) and the phase is kept; the propagation is the exact angular
    spectrum of `proximity_field` for normal incidence, backwards with the
    conjugate transfer function (evanescent orders dropped).

    Parameters
    ----------
    target : ndarray
        Target intensity pattern (any non-negative values), (nx,) or (ny, nx).
    x : ndarray
        Uniform x coordinates.
    gap : float
        Distance at which the pattern forms.
    wavelength : float
        Vacuum wavelength.
    y : ndarray, optional
        Uniform y coordinates of a 2D pattern.
    aperture : ndarray, optional
        0 or 1 per pixel: the area of the hologram (default the whole window).
    n_iter : int
        Iterations.
    n_gap : float
        Index of the gap.
    rng : numpy.random.Generator, optional
        For the random starting phase (default a fixed seed).

    Returns
    -------
    ndarray
        The phase phi of the mask (radians); the mask is aperture*exp(i phi).
    """
    target = np.asarray(target, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    A = np.ones_like(target) if aperture is None else np.asarray(aperture, dtype=float)
    FX, FY = _grid_frequencies(target, x, y)
    H = _transfer(FX, FY, 0.0, 0.0, gap, wavelength, n_gap, 0.0, 1.0)
    H_back = np.conj(H)*(np.abs(H) > 0.999)        # propagating orders only
    amp = np.sqrt(target)
    amp = amp*np.sqrt(A.sum()/max(amp.__pow__(2).sum(), 1e-300))
    phi = 2*np.pi*rng.random(target.shape)
    for _ in range(n_iter):
        E = _ifft(_fft(A*np.exp(1j*phi))*H)
        E = amp*np.exp(1j*np.angle(E))
        phi = np.angle(_ifft(_fft(E)*H_back))
    return phi
