from abc import ABC
import numpy as np


class Ensemble(ABC):
    # Class-level defaults, so that ensembles that have not been evaluated, including ones unpickled from versions
    # without these attributes, have them. ``_free_weights`` are the weights of the free label, normalized to sum to 1
    # when captured and trimmed along with the ensemble; ``None`` means the current weights are the free-label weights.
    log_partition = None
    _free_weights = None

    def __setstate__(self, state):
        # Ensembles pickled before ``weights`` became a property stored it, and ``partition``, as instance attributes,
        # which the properties would hide.
        if 'weights' in state:
            state['_current_weights'] = state.pop('weights')
        state.pop('partition', None)
        self.__dict__.update(state)

    @property
    def weights(self):
        """Relative population of each rotamer.

        Assigning ``weights`` declares them to be the weights of the free label, i.e. of the label without its
        environment: the next :meth:`evaluate` reweights them with the energies of interaction with the environment,
        and ``log_partition`` is ``None`` until then. Changing the array in place instead is not detected, and the next
        evaluation discards the change if the ensemble has been evaluated before."""
        return self._current_weights

    @weights.setter
    def weights(self, value):
        self._set_weights(value)
        self._reset_free_label()

    def _set_weights(self, value):
        """Set ``weights`` without changing the free label, e.g. when reweighting or trimming the ensemble."""
        self._current_weights = value

    @property
    def partition(self):
        """Ratio of the partition function of the label at its site to that of the free label, ``exp(log_partition)``,
        or ``None`` if clashes have not been evaluated. It underflows to 0 when the interactions with the environment
        are extremely unfavorable; use ``log_partition`` in that case."""
        if self.log_partition is None:
            return None
        return float(np.exp(self.log_partition))

    def _reweight_from_free_label(self, energies):
        """Set ``weights`` and ``log_partition`` from external energies, relative to the weights of the free label.

        The free-label weights are captured on the first evaluation after :meth:`_reset_free_label`, e.g. after
        ``weights`` were assigned, so evaluating again, e.g. after the protein has moved, does not count external
        energies twice. Rotamers trimmed since the capture contribute nothing to the partition function at the site.

        Parameters
        ----------
        energies : numpy.ndarray
            External energy of each rotamer, in kcal/mol.
        """
        from .scoring import reweight_rotamers  # scoring imports this module

        if np.size(energies) != np.size(self.weights):
            raise ValueError(
                f'The ensemble has {np.size(energies)} rotamers but {np.size(self.weights)} weights. Assign `weights` '
                f'with one weight per rotamer.'
            )
        if self._free_label_weights() is None:
            self._free_weights = self.weights / self.weights.sum()

        weights, log_z = reweight_rotamers(energies, self.temp, self._free_weights, log_partition=True)
        self._set_weights(weights)
        # log_z is relative to the remaining free weights; the reference is the full free label, which summed to 1.
        self.log_partition = log_z + float(np.log(self._free_weights.sum()))

    def _reset_free_label(self):
        """Declare the current weights to be those of the free label, e.g. after they were assigned or changed by a
        minimization without the environment. Clears ``log_partition`` until the next evaluation."""
        self._free_weights = None
        self.log_partition = None

    def _free_label_weights(self):
        """Captured weights of the free label for the current rotamers, or ``None`` if none have been captured, i.e.
        the current weights are those of the free label."""
        return self._check_stored_weights(self._free_weights, 'free-label')

    def _check_stored_weights(self, stored, kind):
        """Return weights stored for the current rotamers, raising if they no longer match them.

        Assigning ``weights`` resets the stored weights and trimming trims them, so a mismatch means the weights were
        changed without either, which is a bug. Discarding the stored weights would instead take the current weights as
        the reference, which can count external energies or minimization scores twice.

        Parameters
        ----------
        stored : numpy.ndarray or None
            Weights stored for the current rotamers, or ``None`` if none are stored.
        kind : str
            Which weights these are, for the error message.

        Returns
        -------
        stored : numpy.ndarray or None
            ``stored``, unchanged.
        """
        if stored is not None and len(stored) != len(self.weights):
            raise RuntimeError(
                f'The stored {kind} weights are for {len(stored)} rotamers, but the ensemble has {len(self.weights)} '
                f'weights. Assign `weights` to set new weights for the ensemble.'
            )
        return stored

    def _trim_free_label(self, keep_idx):
        """Keep the captured free-label weights of the rotamers at ``keep_idx``; call before trimming ``weights``."""
        if self._free_label_weights() is not None:
            self._free_weights = self._free_weights[keep_idx]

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