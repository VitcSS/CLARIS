import numpy as np
from typing import List, Any, Optional, Dict
from claris.xai.explainer import ModelExplainer
from claris.cbr.vector_db import VectorDatabase


def _classify_outcome(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 0 and y_pred == 1:
        return "FP"
    return "FN"


def initialize_vector_database(
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    feature_names: List[str],
    model: Any,
    db_dimension: int,
    model_type: str = "tree",
    subgroup_metadata: Optional[List[Dict[str, Any]]] = None,
) -> VectorDatabase:
    """
    Constrói o espaço latente S_conf a partir de D_val (calibração), armazenando
    tanto acertos quanto erros tagueados (TP, TN, FP, FN) para suportar:
      - Visão filtrada (is_correct == True) para explicabilidade contrastiva;
      - Visão completa para auditoria de zonas de baixa performance.
    """
    X_arr = np.asarray(X_calib, dtype=np.float32)
    y_arr = np.asarray(y_calib, dtype=int)

    explainer = ModelExplainer(model, X_arr, model_type=model_type)
    vector_db = VectorDatabase(dimension=db_dimension)

    vectors_to_add = []
    metadata_to_add = []

    for idx, instance in enumerate(X_arr):
        instance_reshaped = instance.reshape(1, -1)
        y_pred_raw, features_dict, shap_vector = explainer.predict_and_explain(
            instance_reshaped, feature_names
        )
        y_true = int(y_arr[idx])
        y_pred = int(y_pred_raw)
        is_correct = y_true == y_pred
        outcome_type = _classify_outcome(y_true, y_pred)

        meta: Dict[str, Any] = {
            "instance_id": f"val_{idx}",
            "label": y_true,
            "y_true": y_true,
            "y_pred": y_pred,
            "is_correct": is_correct,
            "outcome_type": outcome_type,
            "features": features_dict,
            "shap_vector": shap_vector.tolist(),
        }

        if subgroup_metadata and idx < len(subgroup_metadata):
            meta["subgroups"] = subgroup_metadata[idx]

        vectors_to_add.append(shap_vector)
        metadata_to_add.append(meta)

    vector_db.add_instances(np.array(vectors_to_add, dtype=np.float32), metadata_to_add)
    return vector_db