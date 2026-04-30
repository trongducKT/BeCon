"""Standalone GPI-LS experiment registry."""

import argparse

from algos.multi_policy.gpi_pd.gpi_pd import GPILS
from algos.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction


ALGOS = {
    "gpi_ls_discrete": GPILS,
    "gpi_ls_continuous": GPILSContinuousAction,
    "gpi-ls": GPILS,
}

SINGLE_OBJECTIVE_ALGOS = []

ENVS_WITH_KNOWN_PARETO_FRONT = [
    "deep-sea-treasure-concave-v0",
    "deep-sea-treasure-v0",
    "minecart-v0",
    "fruit-tree-v0",
]


class StoreDict(argparse.Action):
    """Custom argparse action for storing key:value pairs in a dict."""

    def __init__(self, option_strings, dest, nargs=None, **kwargs):
        self._nargs = nargs
        super().__init__(option_strings, dest, nargs=nargs, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        arg_dict = {}
        for arguments in values:
            key = arguments.split(":")[0]
            value = ":".join(arguments.split(":")[1:])
            arg_dict[key] = eval(value)
        setattr(namespace, self.dest, arg_dict)
