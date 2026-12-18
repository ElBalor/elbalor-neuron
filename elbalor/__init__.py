"""Elbàlor Neuron — complex metabolic neuron with Pearl's three rungs.

The base weights stay frozen; learning happens in three complex memory
matrices, each one a rung of the causal ladder:

    C_obs     rung 1   observational association   P(j | i)
    C_do      rung 2   interventional effect       P(j | do(i))
    C_struct  rung 3   cross-domain invariant mechanisms

Gradients the thermal permeability refuses are not discarded: ``phase_mem``
takes their magnitude and ``GradientReserve`` takes their direction, which is
released into ``C_do`` — an association the neuron can act on, never a write
back into the frozen weight.

Import name: ``elbalor``. (``necro`` is *not* shipped as a module name because
an unrelated package already owns it on PyPI.)
"""

from .activation import NecroComplexActivation
from .linear import NecroComplexLinear
from .architecture_a import PhaseReserveLinear
from .architecture_b import PhaseMemoryLinear
from .architecture_c import PerNeuronSTDPLinear
from .architecture_d import ArchD_STDP_Linear
from .architecture_d_conv import ArchD_Conv2d
from .model import ArchD_MLP
from .graft import (ArchDBranch, apply_archd_mlp_branch,
                    save_archd_branch, load_archd_branch,
                    archd_param_report)
from .orthogonal import project_gradients_orthogonal
from .causal_graph import CausalGraph
from .neuron import ALSGate, ALSComplexActivation, ElbalorNeuron, Rungs
from .gradient_reserve import GradientReserve
from .reserve import (ElbalorGradientReserve, unitary_transport,
                      conservative_transport,
                      project_gradients_orthogonal_with_reserve,
                      project_to_tangent, inject_reserve_release)

__version__ = "0.2.14"
__author__ = "Eric Yaka (Elbàlor, The Digital Necromancer)"
__description__ = (
    "Complex-valued metabolic neuron with phase-space conservation, "
    "Complex-STDP memory and direction-preserving gradient reserve"
)

__all__ = [
    "NecroComplexActivation",
    "NecroComplexLinear",
    "PhaseReserveLinear",
    "PhaseMemoryLinear",
    "PerNeuronSTDPLinear",
    "ArchD_STDP_Linear",
    "ArchD_Conv2d",
    "ArchD_MLP",
    "ArchDBranch", "apply_archd_mlp_branch",
    "save_archd_branch", "load_archd_branch", "archd_param_report",
    "project_gradients_orthogonal",
    "CausalGraph",
    "ALSGate",
    "ALSComplexActivation",
    "ElbalorNeuron",
    "Rungs",
    "GradientReserve",
    "ElbalorGradientReserve", "unitary_transport",
    "conservative_transport",
    "project_gradients_orthogonal_with_reserve",
    "project_to_tangent", "inject_reserve_release",
    "__version__",
]
