from .base import Algorithm
from .informarl import InforMARL
from .informarl_lagr import InforMARLLagr
from .dgppo import DGPPO
from .compose_dgppo import ComposeDGPPO
from .compositional_dgppo import CompositionalDGPPO
from .compositional_warmup_dgppo import CompositionalWarmupDGPPO
from .compositional_local_dgppo import CompositionalLocalDGPPO
from .compositional_penalty_dgppo import CompositionalPenaltyDGPPO
from .hcbfcrpo import HCBFCRPO


def make_algo(algo: str, **kwargs) -> Algorithm:
    if algo == 'informarl':
        return InforMARL(**kwargs)
    elif algo == 'informarl_lagr':
        return InforMARLLagr(**kwargs)
    elif algo == 'dgppo':
        return DGPPO(**kwargs)
    elif algo == 'compose_dgppo':
        return ComposeDGPPO(**kwargs)
    elif algo == 'compositional_dgppo':
        return CompositionalDGPPO(**kwargs)
    elif algo == 'compositional_warmup_dgppo':
        return CompositionalWarmupDGPPO(**kwargs)
    elif algo == 'compositional_local_dgppo':
        return CompositionalLocalDGPPO(**kwargs)
    elif algo == 'compositional_penalty_dgppo':
        return CompositionalPenaltyDGPPO(**kwargs)
    elif algo == 'hcbfcrpo':
        return HCBFCRPO(**kwargs)
    else:
        raise ValueError(f'Unknown algorithm: {algo}')
