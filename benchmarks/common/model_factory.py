import numpy as np
from typing import Tuple, Dict, Any
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from benchmarks.common.data_loaders import DatasetBundle
from claris.cbr.populate_db import initialize_vector_database
from claris.cbr.vector_db import VectorDatabase
from claris.xai.explainer import ModelExplainer


def train_and_calibrate_claris(
    bundle: DatasetBundle,
    model_family: str = "gbdt",
    max_calib_samples: int = 2000,
    seed: int = 42,
) -> Tuple[Any, ModelExplainer, VectorDatabase, Dict[str, float]]:
    """
    Treina o modelo preditivo em D_train e constrói o espaço latente S_conf
    exclusivamente sobre D_val (evitando data leakage e overfitting local).
    """
    if model_family == "rf":
        model = RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=seed, n_jobs=-1
        )
    else:
        model = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.08, random_state=seed
        )

    model.fit(bundle.X_train, bundle.y_train)

    val_preds = model.predict(bundle.X_val)
    test_preds = model.predict(bundle.X_test)
    val_probs = model.predict_proba(bundle.X_val)[:, 1]
    test_probs = model.predict_proba(bundle.X_test)[:, 1]

    metrics = {
        "val_accuracy": round(float(accuracy_score(bundle.y_val, val_preds)), 4),
        "val_auroc": round(float(roc_auc_score(bundle.y_val, val_probs)), 4),
        "test_accuracy": round(float(accuracy_score(bundle.y_test, test_preds)), 4),
        "test_auroc": round(float(roc_auc_score(bundle.y_test, test_probs)), 4),
    }

    # Limita tamanho de calibração para manter tempo de benchmark ágil em bases grandes
    X_cal = bundle.X_val[:max_calib_samples]
    y_cal = bundle.y_val[:max_calib_samples]
    sg_cal = bundle.subgroups_val[:max_calib_samples] if bundle.subgroups_val else None

    vector_db = initialize_vector_database(
        X_calib=X_cal,
        y_calib=y_cal,
        feature_names=bundle.feature_names,
        model=model,
        db_dimension=len(bundle.feature_names),
        model_type="tree",
        subgroup_metadata=sg_cal,
    )

    explainer = ModelExplainer(model, X_cal, model_type="tree")
    return model, explainer, vector_db, metrics