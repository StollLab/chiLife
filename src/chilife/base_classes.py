from abc import ABC
import warnings
import numpy as np
from scipy.special import logsumexp

from .globals import GAS_CONST

# Kinds of energy terms. Internal terms describe the label without its environment, external terms its interactions
# with the environment. Mixed terms contain both and cannot be separated, so no partition function can be computed
# while one is present.
INTERNAL, EXTERNAL, MIXED = 'internal', 'external', 'mixed'
_ENVIRONMENT = (EXTERNAL, MIXED)


def _read_only(array):
    """Read-only view of ``array``, so that changing it in place raises instead of having no effect."""
    view = array.view()
    view.flags.writeable = False
    return view


class Ensemble(ABC):
    """Base class of rotamer ensembles.

    The population of the rotamers is not stored but derived from the prior weights and named energy terms,
    ``weights ∝ prior_weights * exp(-sum(energies) / RT)``. Operations such as :meth:`evaluate` and :meth:`minimize`
    replace their own energy term, so repeating them does not count any energy twice, and the weights and
    ``log_partition`` follow changes of ``temp``.
    """

    def __setstate__(self, state):
        # Ensembles pickled before the weights were derived stored them, and ``partition``, as instance attributes.
        # Their weights may include energies of interaction with the environment, but these cannot be separated
        # anymore, so they become the prior weights.
        weights = state.pop('weights', None)
        if weights is None and '_prior_weights' not in state and 'RE1' in state:
            # Bifunctional ensembles kept their weights in their subunits
            weights = state['RE1'].weights
        state.pop('partition', None)
        state.pop('rot_clash_energy', None)
        self.__dict__.update(state)
        if weights is not None:
            self.prior_weights = weights

    @property
    def prior_weights(self):
        """Weights of the rotamers without energy terms, e.g. from the rotamer library, sampling or a user.

        Assigning ``prior_weights`` starts a new ensemble description: it removes all energy terms, so the weights are
        the normalized prior weights and ``log_partition`` is ``None`` until the next :meth:`evaluate`. Trimming keeps
        the prior weights of the remaining rotamers without normalizing them again."""
        return _read_only(self._prior_weights)

    @prior_weights.setter
    def prior_weights(self, value):
        value = np.array(value, dtype=float).reshape(-1)
        # An ensemble without rotamers, e.g. when none could be placed without clashes, has no weights to check
        if np.any(value < 0) or (len(value) > 0 and not np.any(value > 0)):
            raise ValueError('Prior weights must be non-negative, and at least one must be positive.')
        self._prior_weights = value
        self._energies = {}
        self._trimmed_prior = np.empty(0)
        self._trimmed_internal = np.empty(0)
        self._trimmed_external = np.empty(0)
        self._weights_changed()

    @property
    def energies(self):
        """Energy terms of the rotamers, in kcal/mol, by name, e.g. ``'clash'`` from :meth:`evaluate`."""
        return {name: _read_only(values) for name, (kind, values) in self._energies.items()}

    @property
    def weights(self):
        """Population of each rotamer, normalized to sum to 1: ``prior_weights * exp(-sum(energies) / RT)``.

        Derived on each access and read-only. Assigning ``weights`` is deprecated; it assigns ``prior_weights``."""
        if not self._energies:
            # Exact for normalized prior weights
            return _read_only(self._prior_weights / self._prior_weights.sum())
        log_weights = self._log_weights()
        return _read_only(np.exp(log_weights - logsumexp(log_weights)))

    @weights.setter
    def weights(self, value):
        warnings.warn(
            'Assigning `weights` is deprecated and will be removed in a future version. Assign `prior_weights` '
            'instead, which is what assigning `weights` does.',
            DeprecationWarning,
            stacklevel=2,
        )
        self.prior_weights = value

    @property
    def log_partition(self):
        """Natural logarithm of the ratio of the partition function of the label at its site to that of the free label.

        The free label is the label without its environment: the prior weights with the internal energy terms. At the
        site, the external terms (``'clash'``) are added. Trimming does not change the value: rotamers removed since
        the prior weights were assigned keep contributing, with the energies they had when they were removed, which a
        later :meth:`evaluate` does not update. Rotamers removed while there was no external term contribute to the
        free label only. ``-RT * log_partition`` is the free energy change from placing the label into the environment
        of its site, approximating each rotamer by a single conformation and holding the environment fixed. Negative
        values mean that the interactions with the environment are unfavorable overall.

        ``None`` without an external term, i.e. before :meth:`evaluate`; while a term that mixes internal and external
        energies is present, e.g. after :meth:`RotamerEnsemble.minimize`; once rotamers were removed while such a term
        was present, since their external energy is unknown, even after :meth:`evaluate`, until ``prior_weights`` are
        assigned again; and for an ensemble without rotamers. Values are only comparable between ensembles that use
        the same ``energy_func``, ``temp`` and ``clash_radius``."""
        kinds = {kind for kind, _ in self._energies.values()}
        if (MIXED in kinds or EXTERNAL not in kinds or np.isnan(self._trimmed_external).any()
                or len(self._prior_weights) == 0):
            return None

        with np.errstate(divide='ignore'):
            log_trimmed_free = np.log(self._trimmed_prior) - self._trimmed_internal / self._rt
        log_trimmed_site = log_trimmed_free - self._trimmed_external / self._rt
        log_free = np.concatenate([self._log_weights((INTERNAL,)), log_trimmed_free])
        log_site = np.concatenate([self._log_weights(), log_trimmed_site])
        return float(logsumexp(log_site) - logsumexp(log_free))

    @property
    def partition(self):
        """Ratio of the partition function of the label at its site to that of the free label, ``exp(log_partition)``,
        or ``None`` if ``log_partition`` is ``None``. It underflows to 0 when the interactions with the environment are
        extremely unfavorable; use ``log_partition`` in that case."""
        log_partition = self.log_partition
        return None if log_partition is None else float(np.exp(log_partition))

    @property
    def _rt(self):
        return GAS_CONST * self.temp

    def evaluate(self):
        """Evaluate the interactions of the rotamers with their environment using ``energy_func`` and set them as the
        ``'clash'`` energy term, which determines ``log_partition``.

        The term replaces any earlier term involving the environment, e.g. from an earlier evaluation or
        :meth:`RotamerEnsemble.minimize`, so evaluating again, e.g. after the protein has moved, does not count
        external energies twice. Low-weight rotamers are then trimmed if the ensemble was created with ``trim=True``.
        """
        self._set_energy('clash', self.energy_func(self), EXTERNAL)
        if self._do_trim:
            self.trim_rotamers()

    def _trim_keep_idx(self):
        """Indices of the most populated rotamers that together hold at least ``1 - trim_tol`` of the population."""
        weights = self.weights
        order = np.argsort(weights)[::-1]
        cumulative_weights = np.cumsum(weights[order])
        return order[:max(1, np.count_nonzero(cumulative_weights < 1 - self.trim_tol))]

    def _energy_sum(self, kinds=(INTERNAL, EXTERNAL, MIXED)):
        """Sum of the energy terms of the given kinds for each rotamer."""
        total = np.zeros(len(self._prior_weights))
        for kind, values in self._energies.values():
            if kind in kinds:
                total = total + values
        return total

    def _log_weights(self, kinds=(INTERNAL, EXTERNAL, MIXED)):
        """Unnormalized log weights from the prior weights and the energy terms of the given kinds."""
        with np.errstate(divide='ignore'):
            log_prior = np.log(self._prior_weights)
        return log_prior - self._energy_sum(kinds) / self._rt

    def _set_energy(self, name, values, kind):
        """Set the energy term ``name`` of the given kind, replacing any previous value.

        A term involving the environment (external or mixed) also replaces any other such term: all interactions with
        the environment come from a single evaluation, so they are never counted twice.

        Parameters
        ----------
        name : str
            Name of the term, e.g. ``'clash'``.
        values : ArrayLike
            Energy of each rotamer, in kcal/mol.
        kind : str
            ``INTERNAL``, ``EXTERNAL`` or ``MIXED``.
        """
        values = np.array(values, dtype=float).reshape(-1)
        if len(values) != len(self._prior_weights):
            raise ValueError(
                f'The ensemble has {len(self._prior_weights)} rotamers but {len(values)} {name} energies.'
            )

        # The dict is replaced rather than changed in place: shallow copies of the ensemble, e.g. from copy.copy,
        # share it, and must not change each other's weights.
        previous = self._energies
        if kind in _ENVIRONMENT:
            self._energies = {n: term for n, term in previous.items() if term[0] not in _ENVIRONMENT}
        self._energies = {**self._energies, name: (kind, values)}
        if len(values) > 0 and np.all(np.isneginf(self._log_weights())):
            self._energies = previous
            raise ValueError(
                f'With the {name} energies, no rotamer of the ensemble has a nonzero weight, e.g. because all have '
                f'infinite energies.'
            )
        self._weights_changed()

    def _clear_external(self):
        """Remove the energy terms involving the environment (external and mixed), e.g. after the rotamers moved."""
        # Replaced rather than changed in place, as in _set_energy
        self._energies = {name: term for name, term in self._energies.items() if term[0] not in _ENVIRONMENT}
        self._weights_changed()

    def _trim_weights(self, keep_idx):
        """Keep the prior weights and energy terms of the rotamers at ``keep_idx``.

        The prior weights and energies of the removed rotamers are kept for ``log_partition``. Their external energy is
        infinite, i.e. they contribute nothing at the site, if there is no external term, and unknown (NaN) if there is
        a mixed one, which leaves ``log_partition`` undefined until new prior weights are assigned."""
        keep_idx = np.atleast_1d(np.asarray(keep_idx))
        removed = np.ones(len(self._prior_weights), dtype=bool)
        removed[keep_idx] = False

        self._trimmed_prior = np.concatenate([self._trimmed_prior, self._prior_weights[removed]])
        self._trimmed_internal = np.concatenate([self._trimmed_internal, self._energy_sum((INTERNAL,))[removed]])
        kinds = {kind for kind, _ in self._energies.values()}
        if MIXED in kinds:
            # Removed for a score that mixes internal and external energies: their external energy is unknown, and
            # neither leaving them out nor counting them as infinite gives the partition function at the site.
            removed_external = np.full(removed.sum(), np.nan)
        elif EXTERNAL in kinds:
            removed_external = self._energy_sum((EXTERNAL,))[removed]
        else:
            removed_external = np.full(removed.sum(), np.inf)
        self._trimmed_external = np.concatenate([self._trimmed_external, removed_external])
        self._prior_weights = self._prior_weights[keep_idx]
        self._energies = {name: (kind, values[keep_idx]) for name, (kind, values) in self._energies.items()}
        self._weights_changed()

    def _weights_changed(self):
        """Called after the prior weights, energy terms or rotamers change, e.g. to update sub-ensembles."""

    def __str__(self):
        return (
            f"Ligand ensemble with {np.size(self.weights)} members\n"
            + f"  Name: {self.name}\n"
            + f"  Ligand: {self.res}\n"
            + f"  Site: {self.site}\n"
            + "  Dihedral definitions:\n"
            + "\n".join([f"    {d}" for d in self.dihedral_atoms])
            + "\n"
        )

    def __repr__(self):
        return str(self)

    def update_weight(self, weight: float) -> None:
        """
         Function to assign `self.current_weight`, which is the estimated weight of the rotamer currently occupying the
         attachment site on `self.protein`. This is only relevant if the residue type on `self.protein` is the same as
         the  RotamerLibrary.

        Parameters
        ----------
        weight : float
            New weight for the current residue.
        """
        self.current_weight = weight


class FreeRadical(ABC):
    @property
    def spin_coords(self):
        """get the spin coordinates of the rotamer ensemble"""
        return self.coords[:, self.spin_idx]

    @property
    def spin_centers(self):
        """get the spin center of the rotamers in the ensemble"""
        if len(self.spin_idx) > 0:
            spin_centers = np.average(
                self.spin_coords, weights=self.spin_weights, axis=1
            )
        else:
            spin_centers = np.array([])
        return np.atleast_2d(np.squeeze(spin_centers))

    @property
    def spin_centroid(self):
        """Average location of all the label's `spin_coords` weighted based off of the rotamer weights"""
        return np.average(self.spin_centers, weights=self.weights, axis=0)

    def __str__(self):
        return super().__str__() + f"  spin atoms:\n    {self.spin_atoms}"