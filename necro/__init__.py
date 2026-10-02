from .activation import NecroComplexActivation
from .linear import NecroComplexLinear
from .architecture_a import PhaseReserveLinear
from .architecture_b import PhaseMemoryLinear
from .architecture_c import PerNeuronSTDPLinear
from .architecture_d import ArchD_STDP_Linear
from .architecture_d_conv import ArchD_Conv2d
from .model import ArchD_MLP
# from .model import ArchD_CNN
from .orthogonal import project_gradients_orthogonal
from .causal_graph import CausalGraph

__version__ = "0.1.0"
__author__ = "Eric Yaka (Elbàlor, The Digital Necromancer)"

__all__ = [
    "NecroComplexActivation",
    "NecroComplexLinear",
    "PhaseReserveLinear",
    "PhaseMemoryLinear",
    "PerNeuronSTDPLinear",
    "ArchD_STDP_Linear",
    "ArchD_Conv2d",
    "ArchD_MLP",
    "project_gradients_orthogonal",
    "CausalGraph",
]