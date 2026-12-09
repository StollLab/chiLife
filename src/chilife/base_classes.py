from abc import ABC
import warnings
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from .globals import GAS_CONST

# Energy terms by their role in the partition functions. Internal energies describe the free label, i.e. the label
# without its environment; strain and external energies apply at the site only.
_ENERGY_TERMS = ('internal', 'strain', 'external')


def _read_only(array):
    """Read-only view of ``array``, so that changing it in place raises instead of having no effect."""
    view = array.view()
    view.flags.writeable = False
    return view


def _dihedral_deviation_norm(dihedrals, ref_dihedrals):
    """Norm of the deviation of the dihedrals from the reference dihedrals, both in radians, over the last axis, with
    each deviation wrapped to [-pi, pi]."""
    deviations = np.asarray(dihedrals) - np.asarray(ref_dihedrals)
    deviations = np.arctan2(np.sin(deviations), np.cos(deviations))
    return np.linalg.norm(deviations, axis=-1)


class Ensemble(ABC):
    """Base class of rotamer ensembles.

    The population of the rotamers is not stored but derived from the prior weights and three energy terms, each in
    kcal/mol and stored by its role in the partition functions:

    ``internal_energy``
        Energy of the conformations of the free label, i.e. of the label without its environment. Set by
        :meth:`dRotamerEnsemble.minimize`.
    ``strain_energy``
        Penalty for the deformation of the conformations by the environment. Set by :meth:`RotamerEnsemble.minimize`.
    ``external_energy``
        Interactions of the rotamers with their environment. Set by :meth:`evaluate`.

    The environment is everything except the label residues and their backbone. The weights are
    ``prior_weights * exp(-(internal + strain + external) / RT)``, normalized, with missing terms counting as 0. The
    free label has the weights ``prior_weights * exp(-internal / RT)``, which is the reference of ``log_partition``.
    Operations replace their own term, so repeating them does not count any energy twice, and the weights and
    ``log_partition`` follow changes of ``temp``. Moving the rotamers removes the external term only; replacing the
    conformations, or assigning ``prior_weights``, starts a new description of the ensemble without any term.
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

        Assigning ``prior_weights`` starts a new description of the ensemble: it removes all energy terms, so the
        weights are the normalized prior weights and ``log_partition`` is ``None`` until the next :meth:`evaluate`.
        Trimming keeps the prior weights of the remaining rotamers without normalizing them again."""
        return _read_only(self._prior_weights)

    @prior_weights.setter
    def prior_weights(self, value):
        value = np.array(value, dtype=float).reshape(-1)
        # An ensemble without rotamers, e.g. when none could be placed without clashes, has no weights to check
        if np.any(value < 0) or (len(value) > 0 and not np.any(value > 0)):
            raise ValueError('Prior weights must be non-negative, and at least one must be positive.')
        self._prior_weights = value
        self._start_new_description()

    @property
    def internal_energy(self):
        """Energy of each conformation of the free label, i.e. without the environment, in kcal/mol, or ``None``.

        Part of both the free label and the label at its site, so it does not enter ``log_partition`` directly but
        defines its reference. Set by :meth:`dRotamerEnsemble.minimize`; see there for its components."""
        return self._energy_view('internal')

    @property
    def strain_energy(self):
        """Penalty for the deformation of each conformation by the environment, in kcal/mol, or ``None``.

        Applies at the site only. Set by :meth:`RotamerEnsemble.minimize`; see there for its components. Moving the
        rotamers keeps it, since it describes the conformations."""
        return self._energy_view('strain')

    @property
    def external_energy(self):
        """Interaction of each rotamer with its environment, ``energy_func(self)``, in kcal/mol, or ``None``.

        Applies at the site only. Set by :meth:`evaluate` and removed when the rotamers move. ``log_partition`` is
        only meaningful if ``energy_func`` returns the interaction with the environment, i.e. 0 for an isolated
        label; any per-rotamer energy works for the weights."""
        return self._energy_view('external')

    @property
    def total_energy(self):
        """Sum of the energy terms that are present, ``internal + strain + external``, for each rotamer, in kcal/mol.
        Zeros without any term."""
        return _read_only(self._energy_sum(_ENERGY_TERMS))

    def _energy_view(self, term):
        values = getattr(self, f'_energy_{term}')
        return None if values is None else _read_only(values)

    @property
    def weights(self):
        """Population of each rotamer, normalized to sum to 1:
        ``prior_weights * exp(-(internal + strain + external) / RT)``, with missing energy terms counting as 0.

        Derived on each access and read-only. Assigning ``weights`` is deprecated; it assigns ``prior_weights``."""
        if all(getattr(self, f'_energy_{term}') is None for term in _ENERGY_TERMS):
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

        .. math::

            \\log Z = \\log \\sum_i p_i e^{-(U_i + S_i + E_i)/RT} - \\log \\sum_i p_i e^{-U_i/RT}

        with the prior weights :math:`p`, internal energies :math:`U`, strain energies :math:`S` and external energies
        :math:`E`. ``-RT * log_partition`` is the free energy change from placing the label into the environment of
        its site, approximating each rotamer by a single conformation and holding the environment fixed. Negative
        values mean that placing the label is unfavorable overall.

        The sums include the rotamers removed by trimming since the description of the ensemble started (see
        :py:attr:`prior_weights`), with the energies they had when they were removed, which a later :meth:`evaluate`
        does not update. Rotamers removed without an external term contribute to the free label only.

        ``None`` without an external term, i.e. before :meth:`evaluate`, and for an ensemble without rotamers. The
        value is only meaningful if ``energy_func`` returns the interaction with the environment, i.e. 0 for an
        isolated label, and only comparable between ensembles that use the same ``energy_func``, ``temp`` and
        ``clash_radius``."""
        if self._energy_external is None or len(self._prior_weights) == 0:
            return None

        with np.errstate(divide='ignore'):
            log_trimmed_free = np.log(self._trimmed_prior) - self._trimmed_internal / self._rt
        log_trimmed_site = log_trimmed_free - self._trimmed_site / self._rt
        log_free = np.concatenate([self._log_weights(site=False), log_trimmed_free])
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
        """Evaluate the interactions of the rotamers with their environment using ``energy_func`` and set them as
        ``external_energy``, which determines ``log_partition``.

        The energies replace those of an earlier evaluation, so evaluating again, e.g. after the protein has moved,
        does not count external energies twice. Low-weight rotamers are then trimmed if the ensemble was created with
        ``trim=True``.
        """
        self._set_energy('external', self.energy_func(self))
        if self._do_trim:
            self.trim_rotamers()

    def trim_rotamers(self, keep_idx: ArrayLike = None) -> None:
        """Remove rotamers with small weights from the ensemble.

        Parameters
        ----------
        keep_idx : ArrayLike[int]
            Indices of the rotamers to keep. If None, the most populated rotamers that together hold at least
            ``1 - trim_tol`` of the population are kept.
        """
        if keep_idx is None:
            keep_idx = self._trim_keep_idx()
        self._trim_rotamer_data(keep_idx)
        self._trim_weights(keep_idx)

    def _trim_rotamer_data(self, keep_idx):
        """Keep the conformations of the rotamers at ``keep_idx``; called by :meth:`trim_rotamers` before the weights
        are trimmed.

        Subclasses extend it to trim their own per-rotamer data, or replace it if they store their conformations
        differently, e.g. in subunits."""
        if len(self._prior_weights) == len(self.internal_coords):
            self.internal_coords = self.internal_coords.copy()
            self.internal_coords.use_frames(keep_idx)

        self._coords = self._coords[keep_idx]
        self._dihedrals = self._dihedrals[keep_idx]

    def _trim_keep_idx(self):
        """Indices of the most populated rotamers that together hold at least ``1 - trim_tol`` of the population."""
        weights = self.weights
        order = np.argsort(weights)[::-1]
        cumulative_weights = np.cumsum(weights[order])
        return order[:max(1, np.count_nonzero(cumulative_weights < 1 - self.trim_tol))]

    def _energy_sum(self, terms):
        """Sum of the given energy terms for each rotamer, missing terms counting as 0."""
        total = np.zeros(len(self._prior_weights))
        for term in terms:
            values = getattr(self, f'_energy_{term}')
            if values is not None:
                total = total + values
        return total

    def _log_weights(self, site=True):
        """Unnormalized log weights at the site (all terms), or of the free label (internal energies only)."""
        with np.errstate(divide='ignore'):
            log_prior = np.log(self._prior_weights)
        return log_prior - self._energy_sum(_ENERGY_TERMS if site else ('internal',)) / self._rt

    def _start_new_description(self):
        """Start a new description of the ensemble: remove all energy terms and the records of trimmed rotamers, and
        keep the prior weights. Called when the prior weights are assigned or the conformations are replaced.

        Subclasses extend it to drop their own per-rotamer data that is derived from the conformations or energies."""
        self._energy_internal = None
        self._energy_strain = None
        self._energy_external = None
        # Per-atom breakdown of the external energies, set by some energy functions
        self.atom_energies = None
        self._trimmed_prior = np.empty(0)
        self._trimmed_internal = np.empty(0)
        self._trimmed_site = np.empty(0)
        self._weights_changed()

    def _set_energy(self, term, values):
        """Set an energy term, replacing its previous values.

        Parameters
        ----------
        term : str
            ``'internal'``, ``'strain'`` or ``'external'``.
        values : ArrayLike
            Energy of each rotamer, in kcal/mol.
        """
        if term not in _ENERGY_TERMS:
            raise ValueError(f'Unknown energy term {term!r}; expected one of {", ".join(_ENERGY_TERMS)}.')
        values = np.array(values, dtype=float).reshape(-1)
        if len(values) != len(self._prior_weights):
            raise ValueError(
                f'The ensemble has {len(self._prior_weights)} rotamers but {len(values)} {term} energies.'
            )

        # The array is replaced rather than changed in place: shallow copies of the ensemble, e.g. from copy.copy,
        # share it, and must not change each other's weights.
        attribute = f'_energy_{term}'
        previous = getattr(self, attribute)
        setattr(self, attribute, values)
        if len(values) > 0 and np.all(np.isneginf(self._log_weights())):
            setattr(self, attribute, previous)
            raise ValueError(
                f'With the {term} energies, no rotamer of the ensemble has a nonzero weight, e.g. because all have '
                f'infinite energies.'
            )
        self._weights_changed()

    def _clear_external(self):
        """Remove the external energies, and their per-atom breakdown, e.g. after the rotamers moved."""
        self._energy_external = None
        self.atom_energies = None
        self._weights_changed()

    def _lj_energy(self, coords):
        """The label's own Lennard-Jones energy, in kcal/mol, of one rotamer or of each in a stack of them, over the
        non-bonded atom pairs ``aidx``, ``bidx``."""
        r = np.linalg.norm(coords[..., self.aidx, :] - coords[..., self.bidx, :], axis=-1)

        # Faster to compute lj here
        lj = self.irmin_ij / r
        lj = lj * lj * lj
        lj = lj * lj

        # attractive forces are needed, otherwise this term will perpetually push atoms apart
        return (self.ieps_ij * (lj * lj - 2 * lj)).sum(axis=-1)

    def _trim_weights(self, keep_idx):
        """Keep the prior weights, energy terms and per-atom external energies of the rotamers at ``keep_idx``.

        The prior weights and energies of the removed rotamers are kept for ``log_partition``: their internal energy
        for the free label, and their strain and external energies for the site. Without an external term, their
        energy at the site is infinite, i.e. they contribute to the free label only."""
        keep_idx = np.atleast_1d(np.asarray(keep_idx))
        removed = np.ones(len(self._prior_weights), dtype=bool)
        removed[keep_idx] = False

        if self._energy_external is None:
            removed_site = np.full(removed.sum(), np.inf)
        else:
            removed_site = self._energy_sum(('strain', 'external'))[removed]
        self._trimmed_prior = np.concatenate([self._trimmed_prior, self._prior_weights[removed]])
        self._trimmed_internal = np.concatenate([self._trimmed_internal, self._energy_sum(('internal',))[removed]])
        self._trimmed_site = np.concatenate([self._trimmed_site, removed_site])

        self._prior_weights = self._prior_weights[keep_idx]
        for term in _ENERGY_TERMS:
            values = getattr(self, f'_energy_{term}')
            if values is not None:
                setattr(self, f'_energy_{term}', values[keep_idx])
        if self.atom_energies is not None:
            self.atom_energies = self.atom_energies[keep_idx]
        self._weights_changed()

    def _weights_changed(self):
        """Called after the prior weights, energy terms or rotamers change, e.g. to update sub-ensembles."""

    def __str__(self):
        return (
            f"{type(self).__name__} with {np.size(self.weights)} members\n"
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