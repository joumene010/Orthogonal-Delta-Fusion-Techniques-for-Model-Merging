from typing import Dict, Type


from .base import FusionMethod
from .UniformSoup import UniformSoup
from .GlobalNormOrthoVectorV1 import GlobalNormOrthoVectorV1
from .GlobalNormOrthoVectorV2 import GlobalNormOrthoVectorV2
from .GlobalOrthoVector import GlobalOrthoVector
from .OrthogonalDeltasPerLayerNormV1 import OrthogonalDeltasPerLayerNormV1
from .OrthogonalDeltasPerLayerNormV2 import OrthogonalDeltasPerLayerNormV2
from .OrthogonalDeltasPerLayerScaling import OrthogonalDeltasPerLayerScaling
from .OrthogonalDeltasPerLayer import OrthogonalDeltasPerLayer
from .GlobalOrthoVectorScaling import GlobalOrthoVectorScaling
from .OrthogonalDeltasPerLayerNormV1Fixed import OrthogonalDeltasPerLayerNormV1Fixed

FUSION_REGISTRY: Dict[str, Type[FusionMethod]] = {
    "UniformSoup": UniformSoup,
    "OrthogonalDeltasPerLayerScaling": OrthogonalDeltasPerLayerScaling,
    "OrthogonalDeltasPerLayerNorm": OrthogonalDeltasPerLayerNormV1,
    "OrthogonalDeltasPerLayerNormV1Fixed": OrthogonalDeltasPerLayerNormV1Fixed,
    "OrthogonalDeltasPerLayerNormV2": OrthogonalDeltasPerLayerNormV2,
    "OrthogonalDeltasPerLayer": OrthogonalDeltasPerLayer,
    "GlobalOrthoVectorScaling": GlobalOrthoVectorScaling,
    "GlobalNormOrthoVectorV1": GlobalNormOrthoVectorV1,
    "GlobalNormOrthoVectorV2": GlobalNormOrthoVectorV2,
    "GlobalOrthoVector": GlobalOrthoVector,
}


def register_fusion(name: str):
    """Decorator to register fusion methods."""

    def decorator(cls: Type[FusionMethod]):
        FUSION_REGISTRY[name] = cls
        return cls

    return decorator
