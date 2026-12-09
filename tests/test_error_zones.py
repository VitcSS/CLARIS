import numpy as np
import pytest
from claris.analytics.extractor import DeltaExtractor
from claris.analytics.error_zones import ErrorZoneAuditor


def test_delta_extractor_uses_only_trusted_hits():
    extractor = DeltaExtractor({"f1": "Renda", "f2": "Score"})
    instance_features = {"f1": 3000.0, "f2": 600.0}
    instance_shap = np.array([-0.4, -0.2], dtype=np.float32)

    neighbors_meta = [
        # Erro do modelo (FP) que NÃO deve contaminar as referências de explicação
        {
            "instance_id": "err_1",
            "label": 1,
            "is_correct": False,
            "outcome_type": "FP",
            "features": {"f1": 99999.0, "f2": 999.0},
            "shap_vector": [-0.39, -0.19],
        },
        # Precedente correto da mesma classe (Âncora válida)
        {
            "instance_id": "ok_0",
            "label": 0,
            "is_correct": True,
            "outcome_type": "TN",
            "features": {"f1": 2800.0, "f2": 580.0},
            "shap_vector": [-0.41, -0.21],
        },
        # Precedente correto da classe oposta (Contrafactual válido)
        {
            "instance_id": "ok_1",
            "label": 1,
            "is_correct": True,
            "outcome_type": "TP",
            "features": {"f1": 6500.0, "f2": 750.0},
            "shap_vector": [0.35, 0.25],
        },
    ]

    contract = extractor.extract_deltas(
        instance_id="q_01",
        predicted_class="0",
        instance_features=instance_features,
        instance_shap=instance_shap,
        neighbors_metadata=neighbors_meta,
        distances=[0.1, 0.2, 0.5],
        top_k_features=2,
        n_neighbors=5,
    )

    cf_values = {d.feature_name: d.reference_value for d in contract.divergent_features}
    assert cf_values["Renda"] == 6500.0
    assert cf_values["Score"] == 750.0


def test_error_zone_diagnoses_data_sparsity():
    auditor = ErrorZoneAuditor(
        error_rate_threshold=0.25,
        sparsity_distance_threshold=1.5,
    )
    q_shap = np.array([0.5, -0.3], dtype=np.float32)
    neighbors = [
        {"is_correct": False, "outcome_type": "FN", "shap_vector": [0.4, -0.2]},
        {"is_correct": False, "outcome_type": "FP", "shap_vector": [0.3, -0.1]},
        {"is_correct": True, "outcome_type": "TP", "shap_vector": [0.5, -0.3]},
        {"is_correct": True, "outcome_type": "TN", "shap_vector": [-0.4, 0.2]},
    ]
    # Distância média elevada (3.2 > 1.5) indica subamostragem no treino
    report = auditor.audit_neighborhood("sp_1", q_shap, ["f1", "f2"], neighbors, [3.0, 3.1, 3.3, 3.4])

    assert report.is_low_performance_zone is True
    assert report.local_error_rate == 0.5
    assert report.local_fn_rate == 0.25
    assert report.local_fp_rate == 0.25
    assert report.diagnosed_root_cause == "DATA_SPARSITY"


def test_error_zone_diagnoses_subgroup_bias():
    auditor = ErrorZoneAuditor(
        error_rate_threshold=0.25,
        sparsity_distance_threshold=5.0,
        bias_concentration_threshold=0.70,
    )
    q_shap = np.array([0.4, 0.2], dtype=np.float32)
    neighbors = [
        {"is_correct": False, "outcome_type": "FN", "shap_vector": [0.3, 0.1], "subgroups": {"sex": "Female"}},
        {"is_correct": False, "outcome_type": "FN", "shap_vector": [0.35, 0.15], "subgroups": {"sex": "Female"}},
        {"is_correct": False, "outcome_type": "FN", "shap_vector": [0.32, 0.12], "subgroups": {"sex": "Female"}},
        {"is_correct": True, "outcome_type": "TP", "shap_vector": [0.4, 0.2], "subgroups": {"sex": "Male"}},
    ]
    report = auditor.audit_neighborhood("bi_1", q_shap, ["f1", "f2"], neighbors, [0.4, 0.5, 0.5, 0.6])

    assert report.is_low_performance_zone is True
    assert report.diagnosed_root_cause == "SUBGROUP_BIAS"
    assert report.subgroup_concentration is not None
    assert "sex=Female" in report.subgroup_concentration


def test_error_zone_diagnoses_label_overlap_noise():
    auditor = ErrorZoneAuditor(
        error_rate_threshold=0.25,
        sparsity_distance_threshold=5.0,
        overlap_cosine_threshold=0.90,
    )
    q_shap = np.array([0.6, 0.8], dtype=np.float32)
    # Vizinhos quase colineares no espaço SHAP (cosseno ~ 1.0) mas com rótulos contraditórios
    neighbors = [
        {"is_correct": False, "outcome_type": "FP", "shap_vector": [0.59, 0.79]},
        {"is_correct": False, "outcome_type": "FN", "shap_vector": [0.61, 0.81]},
        {"is_correct": True, "outcome_type": "TP", "shap_vector": [0.60, 0.80]},
        {"is_correct": True, "outcome_type": "TN", "shap_vector": [0.58, 0.78]},
    ]
    report = auditor.audit_neighborhood("ov_1", q_shap, ["f1", "f2"], neighbors, [0.05, 0.06, 0.04, 0.07])

    assert report.is_low_performance_zone is True
    assert report.mean_cosine_similarity >= 0.99
    assert report.diagnosed_root_cause == "LABEL_OVERLAP_NOISE"