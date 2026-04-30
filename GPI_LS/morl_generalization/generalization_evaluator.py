"""Minimal compatibility shim for copied GPI-LS type annotations.

The standalone runner in this repository does not use MORL-Generalization's
domain-randomization evaluator.  The copied GPI-LS implementation imports the
class name for annotations, so this stub keeps the package independent from the
MORL-Generalization directory.
"""


class MORLGeneralizationEvaluator:
    """Placeholder for the original MORL-Generalization evaluator."""

    def eval(self, *args, **kwargs):  # pragma: no cover - only used if explicitly enabled
        raise NotImplementedError(
            "Standalone GPI_LS does not include MORL-Generalization's generalization evaluator."
        )

