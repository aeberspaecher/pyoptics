"""Module that implements IFTA-style algorithms.

All algorithms share common properties:

1. They need a transform from "here" to "there". "Here" will be called
object space, "there" will be called image space.
2. For each space, a method that enforces constraints needs to be given.
3. An error condition needs to be supplied.

The transforms, the constraint enforcers and the stopping condition are all
called with these arguments:

curr_obj, curr_img, old_obj, old_img, i.

References
----------
R. W. Gerchberg and W. O. Saxton, "A practical algorithm for the determination
of phase from image and diffraction plane pictures", Optik 35, 237-246 (1972).

J. R. Fienup, "Phase retrieval algorithms: a comparison", Appl. Opt. 21,
2758-2769 (1982).

F. Wyrowski and O. Bryngdahl, "Iterative Fourier-transform algorithm applied to
computer holography", J. Opt. Soc. Am. A 5, 1058-1065 (1988).

O. Ripoll, V. Kettunen and H. P. Herzig, "Review of iterative Fourier-transform
algorithms for beam shaping applications", Opt. Eng. 43, 2549-2556 (2004).
"""

import numpy as np

from .fft import FT_unitary, inv_FT_unitary


def img_E(img):
    """Energy of a field, the sum of ``|img|**2`` over all pixels."""

    return np.sum(np.abs(img)**2)


def norm_to_E(img, E):
    """Scale a field to the energy E, see `img_E()`."""

    return img*np.sqrt(E)/np.sqrt(img_E(img))


class IFTABase:
    """Base class for IFTA-style algorithms.

    Derived classes take everything they need to construct a forward and a
    backward transform as the constructor's arguments, build the transforms,
    the routines that enforce the constraints and the stopping condition, and
    pass these to this base class, which implements the iteration itself. The
    transforms need not be Fourier transforms: near-field beam shaping works
    with a pair of propagators.

    The target images are not rescaled. Give `obj_I` and `img_I` the same
    energy (`norm_to_E()`), otherwise the amplitude constraint of one space
    changes the energy in each iteration.

    Parameters
    ----------
    to_image_space, to_object_space : callables
        Transforms, called as f(curr_obj, curr_img, old_obj, old_img, i).
    image_space_constrainer, object_space_constrainer : callables
        Return the constrained field, same arguments.
    stopping_condition : callable
        Returns True to end the iteration, same arguments.
    """

    def __init__(self, to_image_space, to_object_space, image_space_constrainer,
                 object_space_constrainer, stopping_condition):

        self.to_image_space = to_image_space
        self.to_object_space = to_object_space
        self.image_space_constrainer = image_space_constrainer
        self.object_space_constrainer = object_space_constrainer
        self.stopping_condition = stopping_condition

    def iterate(self, start_img):
        """Run the iteration.

        Parameters
        ----------
        start_img : 2d array
            Complex start field in the image space.

        Returns
        -------
        obj, img : 2d arrays
            Object field (constrained) and its image (not constrained).
        i : int
            Counter at the end, one more than the number of iterations.
        """

        i = 1
        curr_img = start_img.copy()
        # there is no object before the first transform, zeros stand in for it:
        curr_obj = self.to_object_space(np.zeros_like(start_img), start_img, np.zeros_like(start_img), curr_img, i)
        old_obj = curr_obj.copy()
        old_img = start_img.copy()

        while not self.stopping_condition(curr_obj, curr_img, old_obj, old_img, i):
            old_obj = curr_obj.copy()
            old_img = curr_img.copy()

            curr_obj = self.to_object_space(curr_obj, curr_img, old_obj, old_img, i)
            curr_obj = self.object_space_constrainer(curr_obj, curr_img, old_obj, old_img, i)

            curr_img = self.to_image_space(curr_obj, curr_img, old_obj, old_img, i)
            curr_img = self.image_space_constrainer(curr_obj, curr_img, old_obj, old_img, i)

            i += 1

        curr_obj = self.to_object_space(curr_obj, curr_img, old_obj, old_img, i)
        curr_obj = self.object_space_constrainer(curr_obj, curr_img, old_obj, old_img, i)
        curr_img = self.to_image_space(curr_obj, curr_img, old_obj, old_img, i)

        return curr_obj, curr_img, i


class _FourierIFTA(IFTABase):
    """IFTA between two Fourier planes with a given object intensity.

    Derived classes give the image space constraint as `_img_enforcer()`.

    Parameters
    ----------
    obj_I, img_I : 2d arrays
        Intensities in the object and in the image space.
    N_max : int
        Number of iterations.
    """

    def __init__(self, obj_I, img_I, N_max):

        self.obj_A = np.sqrt(obj_I)
        self.img_A = np.sqrt(img_I)
        super().__init__(
            lambda curr_obj, curr_img, old_obj, old_img, i: FT_unitary(curr_obj),
            lambda curr_obj, curr_img, old_obj, old_img, i: inv_FT_unitary(curr_img),
            self._img_enforcer, self._obj_enforcer,
            lambda curr_obj, curr_img, old_obj, old_img, i: i > N_max)

    def _obj_enforcer(self, curr_obj, curr_img, old_obj, old_img, i):
        """Keep the phase, replace the amplitude by the given one."""

        return self.obj_A*np.exp(1j*np.angle(curr_obj))

    def _img_enforcer(self, curr_obj, curr_img, old_obj, old_img, i):
        raise NotImplementedError


class GS(_FourierIFTA):
    """Gerchberg-Saxton: the amplitudes are replaced in both spaces.

    Parameters
    ----------
    obj_I, img_I : 2d arrays
        Intensities in the object and in the image space.
    N_max : int
        Number of iterations.
    """

    def _img_enforcer(self, curr_obj, curr_img, old_obj, old_img, i):
        """Keep the phase, replace the amplitude by the target."""

        return self.img_A*np.exp(1j*np.angle(curr_img))


class IFTA_HOO(_FourierIFTA):
    """Hybrid output-output algorithm (Ripoll et al. 2004).

    Parameters
    ----------
    obj_I, img_I : 2d arrays
        Intensities in the object and in the image space.
    N_max : int
        Number of iterations.
    beta : number, optional
        Strength of the feedback.
    """

    def __init__(self, obj_I, img_I, N_max, beta=0.9):

        self.beta = beta
        super().__init__(obj_I, img_I, N_max)

    def _img_enforcer(self, curr_obj, curr_img, old_obj, old_img, i):
        """Add beta times the output-output correction to the image."""

        delta = self.img_A*(2*np.exp(1j*np.angle(curr_img)) - np.exp(1j*np.angle(old_img))) - old_img

        return curr_img + self.beta*delta


class IFTA_OverCompensation(_FourierIFTA):
    """Over-compensation: pixels that are too dark get more than the target.

    The amplitude of the previous constrained image is multiplied by the ratio
    of the target to the current amplitude. Only pixels with an amplitude
    within `limits` are changed; the others stay free, so that noise can move
    outside the signal window.

    Parameters
    ----------
    obj_I, img_I : 2d arrays
        Intensities in the object and in the image space.
    N_max : int
        Number of iterations.
    limits : tuple of two numbers, optional
        Range of amplitudes that are corrected, in units of the largest target
        amplitude.
    """

    def __init__(self, obj_I, img_I, N_max, limits=(0.4, 1.4)):

        self.limits = limits
        super().__init__(obj_I, img_I, N_max)

    def _img_enforcer(self, curr_obj, curr_img, old_obj, old_img, i):
        """Correct the amplitudes within the limits, keep their sum."""

        curr_ampl = np.abs(curr_img)
        low, high = (c*np.max(self.img_A) for c in self.limits)
        mask = (curr_ampl > low) & (curr_ampl < high)
        constrained_img = curr_img.copy()
        constrained_img[mask] = (np.abs(old_img[mask])*self.img_A[mask]/curr_ampl[mask]
                                 *np.exp(1j*np.angle(curr_img[mask])))
        constrained_img *= np.sum(curr_ampl)/np.sum(np.abs(constrained_img))

        return constrained_img


def digitize_phase(field, levels):
    """Quantize the phase of a field to a given number of levels.

    Useful for e.g. multi-level beam shaping elements; the range from -pi to pi
    is divided into bins, and each phase is replaced by the center of its bin.

    Parameters
    ----------
    field : array
        Complex field.
    levels : int
        Number of phase levels.

    Returns
    -------
    field : array
        Field with the original amplitude and the quantized phase.
    """

    step = 2*np.pi/levels
    phase = np.angle(field)
    bins = np.minimum(np.floor((phase + np.pi)/step), levels - 1)  # a phase of exactly pi: last bin

    return np.abs(field)*np.exp(1j*(-np.pi + (bins + 0.5)*step))
