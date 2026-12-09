from pydantic import BaseModel, Field
from typing import List, Union, Dict, Optional, Literal


class FeatureDelta(BaseModel):
    feature_name: str = Field(..., description="Nome da variável mapeada no dicionário semântico")
    instance_value: Union[float, str] = Field(..., description="Valor bruto da variável na nova instância")
    reference_value: Union[float, str] = Field(..., description="Valor médio da variável no grupo de referência")
    shap_contribution: float = Field(..., description="Valor direcional de contribuição marginal (SHAP)")


class AnalyticsContract(BaseModel):
    instance_id: str = Field(..., description="Identificador único da inferência")
    predicted_class: str = Field(..., description="Classe final predita pelo modelo")
    convergent_features: List[FeatureDelta] = Field(
        ..., description="Variáveis que matematicamente aproximam a inferência do Grupo Âncora"
    )
    divergent_features: List[FeatureDelta] = Field(
        ..., description="Variáveis que matematicamente afastam a inferência do Grupo Contrafactual"
    )
    distance_metrics: Dict[str, float] = Field(
        ..., description="Métricas espaciais: {'euclidean_distance': float, 'cosine_similarity': float}"
    )


RootCauseType = Literal[
    "STABLE_REGION",
    "DATA_SPARSITY",
    "SUBGROUP_BIAS",
    "LABEL_OVERLAP_NOISE",
]


class ErrorZoneReport(BaseModel):
    instance_id: str = Field(..., description="Identificador da amostra auditada")
    is_low_performance_zone: bool = Field(..., description="True se E_k exceder o limiar crítico")
    local_error_rate: float = Field(..., description="Taxa local de erro E_k na vizinhança k-NN")
    local_fp_rate: float = Field(..., description="Proporção de Falsos Positivos na vizinhança")
    local_fn_rate: float = Field(..., description="Proporção de Falsos Negativos na vizinhança")
    mean_euclidean_distance: float = Field(..., description="Distância Euclidiana média d_E até os k vizinhos")
    mean_cosine_similarity: float = Field(..., description="Similaridade de cosseno média cos(theta) no espaço SHAP")
    diagnosed_root_cause: RootCauseType = Field(..., description="Causa raiz estrutural diagnosticada")
    dominant_error_features: List[str] = Field(
        default_factory=list, description="Variáveis com maior peso SHAP nos erros locais"
    )
    subgroup_concentration: Optional[str] = Field(
        default=None, description="Subgrupo demográfico com concentração anômala de erros, se houver"
    )