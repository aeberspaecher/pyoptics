"""`DampedLeastSquares`: damped least squares with constraints, solves and glass
substitution.
"""

import copy
from collections import namedtuple

import numpy as np

from ..glasses import Glass
from ._configurations import ConfigVariable, MultiConfiguration, Shared, _unwrap, in_configs
from ._glass_choice import _glass_coordinates, _model_glass, _nd_Vd, nearest_glass
from ._helpers import _drop_cache, _lstsq, _pow2_scales, _uncached
from ._variables import GlassAbbe, GlassIndex


# --- the optimizer -----------------------------------------------------------

GlassSubstitution = namedtuple("GlassSubstitution", ["glasses", "start_merit", "merit", "history",
                                                     "tried"])

GlassSubstitution.__doc__ = """Result of DampedLeastSquares.substitute_glasses():
the chosen glasses (surface -> name), the merit function (with the
constraint penalty) before and after, the accepted changes (one dict per
change with ``pass_``, ``surface``, ``old``, ``new``, ``merit``) and the number of candidates
tried (one short optimization each)."""


def _farthest_points(P, k, start):
    """Indices of k rows of P spread by farthest point sampling, starting
    from the point farthest from nothing but `start`."""

    d = np.sum((P - start)**2, axis=1)
    out = []
    for _ in range(min(k, len(P))):
        j = int(np.argmax(d))
        out.append(j)
        d = np.minimum(d, np.sum((P - P[j])**2, axis=1))

    return out

DLSResult = namedtuple("DLSResult", ["system", "x", "merit", "history", "success", "message",
                                     "multipliers"])

DLSResult.__doc__ = """Result of DampedLeastSquares.run(): the optimized
system, its variables x, the merit function (sum of squares of the
operands), the history (one dict per iteration with merit, damping,
violation of the constraints and x), whether it converged, why it stopped
and the Lagrange multipliers of the active constraints of the last step
(name -> multiplier)."""


class DampedLeastSquares:
    """Damped least squares lens optimization with solves and constraints.

    Parameters
    ----------
    system : raytrace.System or MultiConfiguration
        Starting system (copied). With a `MultiConfiguration`, plain
        variables are `Shared` by all configurations, and plain operands,
        solves and constraints are evaluated in every configuration
        (`in_configs()`); per configuration variables are `ConfigVariable`
        objects (`per_configuration()`).
    variables : sequence of Variable
    operands : sequence of callables
        Functions system -> residuals, already divided by their tolerance
        (the factories of this module, or Constraint objects as penalties).
        The merit function is the sum of the squared residuals.
    constraints : sequence of Constraint, optional
        Held with Lagrange multipliers.
    solves : sequence of callables, optional
        Functions that change the system in place after every change of the
        variables, in the order of the list (`solve_paraxial_focus()`,
        `solve_entrance_pupil()`, `solve_curvature_for_efl()`, `solve_for()`
        and the solves by rule, `pickup()`). A parameter that a solve sets
        must not be a variable as well.
    weights : sequence, optional
        Weight of each operand (default 1).
    damping : number, optional
        Initial damping lambda (of every run()).
    jac : {"2-point", "analytic"}, optional
        Jacobian of the residuals: forward differences, or analytic
        derivatives of the real ray trace (`ray_derivatives`, differential
        ray tracing) for the operands that support them
        (`off_axis.field_wavefront()`, `off_axis.zernike_wavefront()`,
        `wavefront()`, `ray_errors()`,
        `polychromatic_ray_errors()`, `spot_rms()`, the chief ray operands
        `distortion()`, `ftheta()`, `image_telecentricity()`,
        `object_telecentricity()` and operands with a ``linearize``
        method). Operands and constraints without real rays (`seidel()`,
        `chromatic()`, `focal_shift()`, `paraxial_target()`,
        `clearances()`, `paraxial_value()`, `center_thickness()`,
        `edge_thickness()`, `total_length()`, `glass_map_constraint()`)
        get central differences on the systems that the linearization
        builds anyway; other operands and constraints get forward
        differences, the variables that the differential trace does not
        cover central differences, of complete evaluations (see
        `ray_derivatives` for the full list). Solves are differentiated with
        the system (their paraxial effect by central differences). With a
        `MultiConfiguration`, each configuration is linearized on its own
        (the columns of variables of other configurations are zero). Faster
        for many variables and ray traced operands, slower for small or
        paraxial problems: see "When analytic Jacobians pay off" in
        `ray_derivatives`.
    """

    def __init__(self, system, variables, operands, constraints=(), solves=(), weights=None,
                 damping=1e-2, jac="2-point"):
        self.multi = isinstance(system, MultiConfiguration)
        self.variables = [self._variable(v) for v in variables]
        self.operands = [self._function(op, True) for op in operands]
        self.constraints = [self._constraint(c) for c in constraints]
        self.solves = [self._function(s, False) for s in solves]
        self.weights = np.ones(len(self.operands)) if weights is None else np.asarray(weights, float)
        self.damping = damping
        if jac not in ("2-point", "analytic"):
            raise ValueError("jac is '2-point' or 'analytic'.")
        self.jac = jac
        self.system = self._solve(_uncached(system))
        self._scale = np.array([v.typical(self.system) for v in self.variables])

    def _variable(self, v):
        if self.multi and not isinstance(v, (Shared, ConfigVariable)):
            return Shared(v)
        return v

    def _function(self, f, weighted):
        if not self.multi:
            return f
        if isinstance(f, in_configs):
            return f.with_weighting(weighted)
        return in_configs(f, weighted=weighted)

    def _constraint(self, c):
        if not self.multi:
            return c
        other = copy.copy(c)
        other.function = self._function(c.function, False)

        return other

    def _solve(self, system):
        for s in self.solves:
            s(system)
        _drop_cache(system)

        return system

    @property
    def x(self):
        """Current values of the variables."""

        return np.array([v.get(self.system) for v in self.variables])

    def system_at(self, x):
        """Copy of the system with the variables x (and the solves applied).

        Parameters
        ----------
        x : array

        Returns
        -------
        raytrace.System
        """

        system = _uncached(self.system)
        for v, value in zip(self.variables, x):
            v.set(system, value)

        return self._solve(system)

    def residuals(self, system=None):
        """Weighted operand residuals of a system (default: the current
        one).

        Parameters
        ----------
        system : raytrace.System, optional

        Returns
        -------
        array
        """

        system = self.system if system is None else system
        with np.errstate(all="ignore"):
            r = [w*np.atleast_1d(op(system)) for w, op in zip(self.weights, self.operands)]
        _drop_cache(system)

        return np.concatenate(r) if r else np.zeros(0)

    def constraint_values(self, system=None):
        """Values of all constraints (concatenated) and their signed
        violations divided by the tolerances."""

        system = self.system if system is None else system
        if not self.constraints:
            return np.zeros(0), np.zeros(0)
        v = [c.values(system) for c in self.constraints]
        viol = [c.violation(vk)/c.tolerance for c, vk in zip(self.constraints, v)]

        return np.concatenate(v), np.concatenate(viol)

    def merit(self, system=None):
        """Merit function: the sum of the squared residuals."""

        return float(np.sum(self.residuals(system)**2))

    def merit_by_configuration(self, system=None):
        """Share of each configuration in the merit function (with a
        `MultiConfiguration`).

        Parameters
        ----------
        system : MultiConfiguration, optional
            Default: the current one.

        Returns
        -------
        array
            Sum of the squared weighted residuals per configuration.
        """

        system = self.system if system is None else system
        if not self.multi:
            return np.array([self.merit(system)])
        out = np.zeros(len(system.configs))
        with np.errstate(all="ignore"):
            for w, op in zip(self.weights, self.operands):
                for k, v in op.per_config(system).items():
                    out[k] += np.sum((w*np.atleast_1d(v))**2)
        _drop_cache(system)

        return out

    def _constraint_info(self):
        lo, hi, tol, names = [], [], [], []
        for c in self.constraints:
            m = len(c.values(self.system))
            lo += [-np.inf if c.lower is None else c.lower]*m
            hi += [np.inf if c.upper is None else c.upper]*m
            tol += [c.tolerance]*m
            names += [c.name if m == 1 else "{}[{}]".format(c.name, k) for k in range(m)]

        return np.array(lo), np.array(hi), np.array(tol), names

    def jacobian(self, system=None):
        """Jacobians of the residuals and of the constraint values with
        respect to the variables (forward differences, or analytic with
        jac="analytic"; each column is the sensitivity of the operands to
        one variable).

        Parameters
        ----------
        system : raytrace.System, optional
            Default: the current system.

        Returns
        -------
        J : (residuals, variables) array
        A : (constraint values, variables) array
        r : residuals at the system
        g : constraint values at the system
        """

        system = self.system if system is None else system
        if self.jac == "analytic" and system is self.system:
            return self._analytic_jacobian()
        r = self.residuals(system)
        g = self.constraint_values(system)[0]
        J, A = self._columns(self.variables, self._scale, system, r, g)

        return J, A, r, g

    def linearization(self):
        """`ray_derivatives.Linearization` of the current system with respect
        to the variables (solves included).

        Returns
        -------
        ray_derivatives.Linearization
        """

        from ..ray_derivatives import Linearization

        return Linearization(self.system_at, self.x, 1e-5*self._scale, system=self.system,
                             analyse=not self.multi)

    def _analytic_jacobian(self):
        lin = self.linearization()
        rs, Js = [], []
        if self.multi:
            # one linearization per configuration with all the variables (those
            # of other configurations give zero columns)
            per = [lin.mapped(lambda mc, k=k: mc.configs[k]) for k in range(len(self.system.configs))]
            for w, op in zip(self.weights, self.operands):
                for k in op.which(self.system):
                    r, J = per[k].jacobian(op.function)
                    if op.weighted:
                        r, J = self.system.weights[k]*r, self.system.weights[k]*J
                    rs.append(w*r)
                    Js.append(w*J)
        else:
            for w, op in zip(self.weights, self.operands):
                r, J = lin.jacobian(op)
                rs.append(w*r)
                Js.append(w*J)
        _drop_cache(self.system)
        r = np.concatenate(rs) if rs else np.zeros(0)
        J = np.concatenate(Js) if Js else np.zeros((0, len(self.variables)))
        g = self.constraint_values()[0]
        A = [c.function.linearize(lin)[1] if hasattr(c.function, "linearize")
             else lin.forward_difference(c.values) for c in self.constraints]
        A = np.concatenate(A) if A else np.zeros((0, len(self.variables)))

        return J, A, r, g

    def _columns(self, variables, scales, system, r, g):
        """Forward difference columns of the residuals and constraint
        values for variables."""

        J = np.zeros((len(r), len(variables)))
        A = np.zeros((len(g), len(variables)))
        for k, v in enumerate(variables):
            h = 1e-6*scales[k]
            lo, hi = v.bounds
            x0 = v.get(system)
            if hi is not None and x0 + h > hi:
                h = -h
            s = self._solve(v.perturbed(system, h))
            h = v.get(s) - x0 if v.get(s) != x0 else h  # the step actually taken
            J[:, k] = (self.residuals(s) - r)/h
            if len(g):
                A[:, k] = (self.constraint_values(s)[0] - g)/h

        return J, A

    def predicted_gain(self, candidates, damping=None, jacobian=None):
        """Predicted decrease of the merit function if groups of variables
        were added, from the linearized operands (a ranking of candidates,
        e.g. of the surfaces for an asphere).

        For each group, one damped least squares step with the current
        variables and the group is solved, with the constraints that are
        active (violated or at their bound) held at their current values to
        first order, and its
        predicted merit function is compared with that of the same step with
        the current variables alone. At a minimum of the current variables
        the gain is that part of the residuals that the new columns of the
        Jacobian reach and the old ones do not (it is zero for a variable
        that only repeats what the others do).

        Parameters
        ----------
        candidates : dict or sequence
            name -> sequence of Variable (or a sequence of sequences, named
            by their index).
        damping : number, optional
            lambda of the steps (default: the initial damping).
        jacobian : tuple, optional
            (J, A, r, g) of the current variables from `jacobian()`, to
            reuse.

        Returns
        -------
        gains : dict
            name -> predicted decrease of the merit function.
        base : float
            Predicted merit function of the step with the current
            variables alone.
        """

        if not isinstance(candidates, dict):
            candidates = dict(enumerate(candidates))
        candidates = {k: [self._variable(v) for v in group] for k, group in candidates.items()}
        lam = self.damping if damping is None else damping
        J, A, r, g = self.jacobian() if jacobian is None else jacobian
        self._lo, self._hi, tol, _ = self._constraint_info()
        active = (self._lo == self._hi) | (g <= self._lo + 1e-3*tol) | (g >= self._hi - 1e-3*tol)
        target = g  # held where they are: the gain is not mixed with the cost of restoring them
        scale = self._scale

        def predicted(Jx, Ax, sx):
            self._scale = sx
            try:
                dx = self._step(Jx, Ax, r, target, g, lam, active, np.zeros(len(sx), bool))[0]
            finally:
                self._scale = scale
            return float(np.sum((r + Jx @ dx)**2))

        base = predicted(J, A, scale)
        gains = {}
        for name, group in candidates.items():
            group = list(group)
            sc = np.array([v.typical(self.system) for v in group])
            Jc, Ac = self._columns(group, sc, self.system, r, g)
            gains[name] = base - predicted(np.hstack([J, Jc]), np.hstack([A, Ac]),
                                           np.concatenate([scale, sc]))

        return gains, base

    def _step(self, J, A, r, target, g, lam, active, bounds):
        """Damped least squares step in scaled variables with the active
        constraints held to first order (a step that overflows for a huge
        damping is rejected by the caller)."""

        with np.errstate(over="ignore", invalid="ignore"):
            return self._step_unchecked(J, A, r, target, g, lam, active, bounds)

    def _step_unchecked(self, J, A, r, target, g, lam, active, bounds):

        D = self._scale
        n = len(D)
        Js = J*D
        # Marquardt's damping diag(J^T J), from the column norms (J^T J
        # itself is never formed: it squares the condition number)
        norms = np.sqrt(np.sum(Js**2, axis=0))
        dd = np.maximum(norms**2, 1e-9*max(np.max(norms**2, initial=0.0), 1e-30) + 1e-30)
        free = np.ones(n, bool)
        free[bounds] = False
        n_active = int(np.sum(active))
        if not np.isfinite(lam):
            return np.zeros(n), np.zeros(n_active)  # the limit of infinite damping
        # exact equilibration: powers of two that bring the column norms
        # near 1 (they change no bit of the mantissas)
        E = _pow2_scales(norms[free])
        Jt = Js[:, free]*E
        w = np.sqrt(lam)*(np.sqrt(dd[free])*E)  # damping rows, sqrt(lambda D)
        if not (np.all(np.isfinite(Jt)) and np.all(np.isfinite(r))):
            return np.full(n, np.nan), np.zeros(n_active)
        if n_active:
            At = (A*D)[np.ix_(active, free)]*E
            b = (target - g)[active]
            # null space method (better conditioned than the KKT matrix):
            # dt = dt_p + Z y with At dt_p = b and At Z = 0
            U, sv, Vt = np.linalg.svd(At)
            rank = int(np.sum(sv > 1e-10*sv[0])) if len(sv) and sv[0] > 0 else 0
            dt_p = Vt[:rank].T @ ((U[:, :rank].T @ b)/sv[:rank])
            Z = Vt[rank:].T
        else:
            dt_p, Z = np.zeros(len(E)), np.eye(len(E))
        dt = dt_p
        if Z.shape[1]:
            # min |r + Jt dt|^2 + |w dt|^2 over y, as the least squares
            # problem of the stacked matrix [diag(w); Jt] (Moré 1978); the
            # damping rows come first: they are the heavy rows for a large
            # lambda, and below the others the step would lose
            # sqrt(lambda) eps of its relative accuracy (Powell and Reid 1969)
            M = np.vstack([w[:, None]*Z, Jt @ Z])
            rhs = -np.concatenate([w*dt_p, r + Jt @ dt_p])
            dt = dt_p + Z @ _lstsq(M, rhs)
        if n_active:
            # J^T r + (J^T J + lambda D) dt + A^T mu = 0 (same mu in every scaling)
            grad = Jt.T @ (r + Jt @ dt) + w*(w*dt)
            mu = _lstsq(At.T, -grad)
        else:
            mu = np.zeros(0)
        dx = np.zeros(n)
        dx[free] = dt*E*D[free]

        return dx, mu

    def step(self, damping):
        """One damped least squares step from the current system (equality
        constraints held to first order, inequalities ignored), without
        taking it.

        Parameters
        ----------
        damping : number
            lambda; 0 is the Gauss-Newton step, large values give short
            steps along the scaled steepest descent.

        Returns
        -------
        dx : array
            Change of the variables.
        """

        J, A, r, g = self.jacobian()
        self._lo, self._hi = self._constraint_info()[:2]
        active = self._lo == self._hi

        return self._step(J, A, r, np.clip(g, self._lo, self._hi), g, damping, active,
                          np.zeros(len(self.variables), bool))[0]

    def _penalty(self, viol):
        return self.constraint_weight*float(np.sum(viol**2))

    def run(self, max_iterations=50, ftol=1e-6, constraint_weight=1e4, verbose=False):
        """Optimize.

        Parameters
        ----------
        max_iterations : int, optional
            Number of Jacobians (outer iterations).
        ftol : number, optional
            Stop when an accepted step lowers the merit function by less
            than this fraction and the constraints hold.
        constraint_weight : number, optional
            Weight of the squared constraint violations (in tolerances)
            against the merit function when steps are accepted or rejected.
        verbose : bool, optional
            Print one line per iteration.

        Returns
        -------
        DLSResult
        """

        self.constraint_weight = constraint_weight
        self._lo, self._hi, tol, names = self._constraint_info()
        lam = self.damping
        nu = 2.0
        lam_ok = lam
        history = []
        success, message, multipliers = False, "maximum number of iterations", {}
        x = self.x
        phi = self.merit() + self._penalty(self.constraint_values()[1])
        for it in range(max_iterations):
            J, A, r, g = self.jacobian()
            viol = self.constraint_values()[1]
            history.append(dict(merit=float(np.sum(r**2)), damping=lam,
                                violation=float(np.max(np.abs(viol), initial=0.0)), x=x.copy()))
            if verbose:
                print("{:3d}  merit {:.6g}  damping {:.3g}  violation {:.3g}".format(
                    it, history[-1]["merit"], lam, history[-1]["violation"]))
            # variables at a bound that the gradient pushes outwards stay:
            grad = J.T @ r
            at_bound = np.array([(v.bounds[0] is not None and xi <= v.bounds[0] and gi > 0)
                                 or (v.bounds[1] is not None and xi >= v.bounds[1] and gi < 0)
                                 for v, xi, gi in zip(self.variables, x, grad)], bool)
            accepted = False
            restore = 1.0
            for _ in range(30):
                # active set: equalities, violated inequalities and those that
                # the step would violate; violated constraints are restored
                # by the fraction restore, which halves with every rejected
                # step (far from the constraints, the linearized restoring
                # step can be much too long, and the damping does not
                # shorten it)
                active = (self._lo == self._hi) | (g < self._lo) | (g > self._hi)
                target = np.clip(g, self._lo, self._hi)
                if restore < 1.0:
                    target = g + restore*(target - g)
                # variables that the step would take beyond a bound go to the
                # bound and stay there for this step, and the others are
                # solved again with that change (a clipped step would break
                # the linearized constraints)
                fixed = at_bound.copy()
                shift = np.zeros(len(x))
                for _ in range(len(x) + 1):
                    r_s, g_s = r + J @ shift, g + A @ shift
                    for _ in range(len(g) + 1):
                        dx, mu = self._step(J, A, r_s, target, g_s, lam, active, fixed)
                        dx = dx + shift
                        g_pred = g + A @ dx
                        below = ~active & (g_pred < self._lo - 1e-3*tol)
                        above = ~active & (g_pred > self._hi + 1e-3*tol)
                        if not np.any(below | above):
                            break
                        target = np.where(below, self._lo, np.where(above, self._hi, target))
                        active |= below | above
                    clipped = np.array([v.clip(xi + d) for v, xi, d in zip(self.variables, x, dx)])
                    hit = ~fixed & (clipped != x + dx)
                    if not np.any(hit):
                        break
                    fixed |= hit
                    shift[hit] = clipped[hit] - x[hit]
                x_new = np.array([v.clip(xi + d) for v, xi, d in zip(self.variables, x, dx)])
                try:
                    s_new = self.system_at(x_new)
                    phi_new = self.merit(s_new) + self._penalty(self.constraint_values(s_new)[1])
                except (ValueError, ArithmeticError, NotImplementedError, np.linalg.LinAlgError):
                    phi_new = np.inf  # the solves or the paraxial trace fail: a step too far
                if np.isfinite(phi_new) and phi_new < phi:
                    # gain ratio for Nielsen's update
                    Js = J @ dx
                    predicted = float(np.sum(r**2) - np.sum((r + Js)**2))
                    rho = (phi - phi_new)/predicted if predicted > 0 else 0.5
                    lam *= max(1/3, 1 - (2*rho - 1)**3)
                    nu = 2.0
                    lam_ok = lam
                    accepted = True
                    break
                lam *= nu
                nu *= 2
                restore *= 0.5
            if not accepted:
                success, message = True, "no step lowers the merit function (local minimum)"
                break
            gain = (phi - phi_new)/max(phi, 1e-300)
            self.system, x, phi = s_new, x_new, phi_new
            viol = self.constraint_values()[1]
            if gain < ftol and np.all(np.abs(viol) < 1e-3):
                success, message = True, "converged"
                break
        r = self.residuals()
        g, viol = self.constraint_values()
        history.append(dict(merit=float(np.sum(r**2)), damping=lam,
                            violation=float(np.max(np.abs(viol), initial=0.0)), x=x.copy()))
        history[-1]["damping"] = lam_ok
        if len(g) and history[:-1]:
            # multipliers of the constraints at their bounds at the end (with
            # the last Jacobian): the gradient of the merit function that
            # they balance, J^T r + A^T mu = 0
            active = ((self._lo == self._hi) | (g <= self._lo + 1e-3*tol)
                      | (g >= self._hi - 1e-3*tol))
            if np.any(active):
                D = self._scale
                mu = np.linalg.lstsq((A*D)[active].T, -(J*D).T @ r, rcond=None)[0]
                multipliers = dict(zip([n for n, a in zip(names, active) if a], mu))

        return DLSResult(self.system.copy(), x, float(np.sum(r**2)), history, success, message,
                         multipliers)

    def report(self, names=None):
        """Share of each operand in the merit function and the state of the
        constraints, as text.

        Parameters
        ----------
        names : sequence of str, optional
            Names of the operands (default: operand 1, 2, ...).

        Returns
        -------
        str
        """

        names = names or ["operand {}".format(k + 1) for k in range(len(self.operands))]
        parts = [np.sum((w*np.atleast_1d(op(self.system)))**2)
                 for w, op in zip(self.weights, self.operands)]
        _drop_cache(self.system)
        total = max(sum(parts), 1e-300)
        lines = ["merit function {:.6g}".format(sum(parts))]
        for n, p in zip(names, parts):
            lines.append("  {:28s} {:12.5g}  {:6.1f} %".format(n, p, 100*p/total))
        if self.multi:
            for n, p in zip(self.system.names, self.merit_by_configuration()):
                lines.append("  {:28s} {:12.5g}  {:6.1f} %".format(n, p, 100*p/total))
        for c in self.constraints:
            v = c.values(self.system)
            ok = np.all(np.abs(c.violation(v)) <= 1e-3*c.tolerance)
            lines.append("  {:28s} {}  [{}, {}]  {}".format(
                c.name, np.array2string(v, precision=5), c.lower, c.upper,
                "ok" if ok else "VIOLATED"))

        return "\n".join(lines)

    def snap_glasses(self, catalog=None):
        """Replace every model glass that is a variable by the nearest
        catalogue glass and drop its variables (and glass map constraints).

        Parameters
        ----------
        catalog : dict or glasses.Catalog, optional
            name -> (n_d, V_d), default `GLASSES`, or a catalogue of real
            glasses (`pyoptics.glasses`), whose dispersion formulas then
            replace the Abbe model.

        Returns
        -------
        dict
            surface -> name of the chosen glass.
        """

        surfaces = sorted({_unwrap(v).surface for v in self.variables
                           if isinstance(_unwrap(v), (GlassIndex, GlassAbbe))})
        systems = self.system.configs if self.multi else [self.system]
        chosen = {}
        for i in surfaces:
            name, g = nearest_glass(*_model_glass(systems[0].surfaces[i]), catalog)
            for s in systems:
                s.surfaces[i].material = g
                s.surfaces[i].label = name
            chosen[i] = name
        self.variables = [v for v in self.variables
                          if not isinstance(_unwrap(v), (GlassIndex, GlassAbbe))]
        self.constraints = [c for c in self.constraints
                            if not any(c.name == "glass_map{}".format(i) for i in surfaces)]
        self.system = self._solve(self.system)
        self._scale = np.array([v.typical(self.system) for v in self.variables])

        return chosen

    def substitute_glasses(self, catalog, surfaces=None, broad=24, neighbours=6, passes=2,
                           iterations=8, constraint_weight=1e4, verbose=False):
        """Choose catalogue glasses by trying them: a greedy search over the
        glass of each element, after the Glass Expert of CODE V.

        For every glass surface in turn, each candidate glass is put in, the
        other variables are re-optimized for a few iterations and the
        candidate with the lowest merit function (plus the penalty of the
        constraints) is kept if it beats the current glass. The first pass
        tries ``broad`` glasses spread over the whole glass map (farthest
        point sampling from the current glass, so that very different
        glasses get a chance), the following passes the ``neighbours``
        glasses nearest to the current one on the map. Unlike
        `snap_glasses()`, which takes the nearest glass to a model glass,
        this sees the whole effect of a glass (its partial dispersion, its
        index at every wavelength) on the corrected lens; the price is one
        short optimization per candidate. The glasses that a candidate
        replaces need not be model glasses; glass variables
        (`GlassIndex`, `GlassAbbe`) of the surfaces are dropped first.

        Parameters
        ----------
        catalog : glasses.Catalog or dict
            Candidate glasses, name -> Glass (or model glass (n_d, V_d)).
            Glasses whose formula does not cover the wavelengths of the
            system are left out.
        surfaces : sequence of int, optional
            Surfaces behind which the glasses start. Default: every
            surface with a catalogue glass or a glass variable.
        broad : int, optional
            Candidates of the first pass (0: start with the neighbours).
        neighbours : int, optional
            Candidates of the following passes.
        passes : int, optional
        iterations : int, optional
            Damped least squares iterations per candidate.
        constraint_weight : number, optional
            Weight of the squared constraint violations in the comparison.
        verbose : bool, optional
            Print each accepted glass.

        Returns
        -------
        GlassSubstitution
        """

        systems = self.system.configs if self.multi else [self.system]
        if surfaces is None:
            surfaces = sorted({i for i, srf in enumerate(systems[0].surfaces)
                               if isinstance(srf.material, Glass)}
                              | {_unwrap(v).surface for v in self.variables
                                 if isinstance(_unwrap(v), (GlassIndex, GlassAbbe))})
        surfaces = list(surfaces)
        for i in surfaces:
            if isinstance(systems[0].surfaces[i].material, tuple):
                name, g = nearest_glass(*_model_glass(systems[0].surfaces[i]), catalog)
                self._put_glass(i, name, g)
        self.variables = [v for v in self.variables
                          if not (isinstance(_unwrap(v), (GlassIndex, GlassAbbe))
                                  and _unwrap(v).surface in surfaces)]
        self.constraints = [c for c in self.constraints
                            if not any(c.name == "glass_map{}".format(i) for i in surfaces)]
        self._scale = np.array([v.typical(self.system) for v in self.variables])
        waves = [srf.wavelength_nm for srf in systems]
        catalog = {k: g for k, g in catalog.items()
                   if not isinstance(g, Glass) or all(g.in_range(w) for w in waves)}
        names = list(catalog)
        P = np.array([_glass_coordinates(*_nd_Vd(catalog[k])) for k in names])

        def score(opt):
            viol = opt.constraint_values()[1]
            return opt.merit() + constraint_weight*float(np.sum(viol**2))

        def label(i):
            srf = (self.system.configs[0] if self.multi else self.system).surfaces[i]
            return srf.label if srf.label else getattr(srf.material, "name", str(srf.material))

        self.constraint_weight = constraint_weight
        best = score(self)
        start = best
        history = []
        tried = 0
        for p in range(passes):
            changed = False
            for i in surfaces:
                current = label(i)
                here = _glass_coordinates(*_model_glass(
                    (self.system.configs[0] if self.multi else self.system).surfaces[i]))
                if p == 0 and broad:
                    pick = _farthest_points(P, broad, here)
                else:
                    pick = np.argsort(np.sum((P - here)**2, axis=1), kind="stable")[:neighbours + 1]
                state = (self.system, self._scale)
                winner = None
                for k in pick:
                    if names[k] == current:
                        continue
                    trial = copy.copy(self)
                    trial.system = _uncached(self.system)
                    trial._put_glass(i, names[k], catalog[names[k]])
                    trial.system = trial._solve(trial.system)
                    trial._scale = np.array([v.typical(trial.system) for v in trial.variables])
                    try:
                        trial.run(max_iterations=iterations, constraint_weight=constraint_weight)
                        m = score(trial)
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        m = np.inf
                    tried += 1
                    if np.isfinite(m) and m < best*(1 - 1e-9):
                        best, winner = m, (names[k], trial.system)
                if winner is not None:
                    self.system = winner[1]
                    self._scale = np.array([v.typical(self.system) for v in self.variables])
                    history.append(dict(pass_=p, surface=i, old=current, new=winner[0],
                                        merit=best))
                    changed = True
                    if verbose:
                        print("pass {} surface {}: {} -> {}, merit {:.6g}".format(
                            p, i, current, winner[0], best))
                else:
                    self.system, self._scale = state
            if not changed and p > 0:
                break

        return GlassSubstitution({i: label(i) for i in surfaces}, start, best, history, tried)

    def _put_glass(self, i, name, glass):
        systems = self.system.configs if self.multi else [self.system]
        for srf in systems:
            srf.surfaces[i].material = glass if isinstance(glass, Glass) else tuple(glass)
            srf.surfaces[i].n_after = None
            srf.surfaces[i].label = name
        _drop_cache(self.system)
