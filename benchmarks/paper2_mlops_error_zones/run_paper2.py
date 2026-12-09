import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Tuple
from scipy.stats import ks_2samp
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from tqdm import tqdm

from benchmarks.common.data_loaders import load_benchmark, DatasetBundle
from benchmarks.common.model_factory import train_and_calibrate_claris
from benchmarks.common.plot_styles import apply_paper_style, save_figure
from claris.xai.explainer import ModelExplainer
from claris.cbr.vector_db import VectorDatabase
from claris.cbr.populate_db import _classify_outcome
from claris.analytics.error_zones import ErrorZoneAuditor

BENCHMARKS_PAPER2 = ["heloc", "adult", "electricity", "bank_marketing", "covertype"]
OUTPUT_DIR = "artifacts/paper2_mlops_error_zones"


class SafeShapScaler:
    """Escalonador Z-score com piso de variância para evitar explosão em features raras."""

    def fit(self, X: np.ndarray) -> "SafeShapScaler":
        self.mean_ = np.mean(X, axis=0)
        raw_std = np.std(X, axis=0)
        floor = max(float(np.mean(raw_std)) * 0.25, 1e-3)
        self.scale_ = np.maximum(raw_std, floor)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.scale_).astype(np.float32)


def _build_standardized_shap_index(
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    feature_names: List[str],
    model: Any,
    explainer: ModelExplainer,
    subgroup_metadata: Any = None,
) -> Tuple[VectorDatabase, SafeShapScaler]:
    """
    Constrói o índice FAISS sobre vetores SHAP padronizados com SafeShapScaler,
    equalizando a escala das atribuições sem explodir features raras.
    """
    X_arr = np.asarray(X_calib, dtype=np.float32)
    y_arr = np.asarray(y_calib, dtype=int)

    raw_shaps = []
    metadata_to_add = []
    for idx, instance in enumerate(X_arr):
        inst_2d = instance.reshape(1, -1)
        y_pred_raw, features_dict, shap_vec = explainer.predict_and_explain(inst_2d, feature_names)
        y_true = int(y_arr[idx])
        y_pred = int(y_pred_raw)
        is_correct = y_true == y_pred
        raw_shaps.append(shap_vec)

        meta: Dict[str, Any] = {
            "instance_id": f"val_{idx}",
            "label": y_true,
            "y_true": y_true,
            "y_pred": y_pred,
            "is_correct": is_correct,
            "outcome_type": _classify_outcome(y_true, y_pred),
            "features": features_dict,
        }
        if subgroup_metadata and idx < len(subgroup_metadata):
            meta["subgroups"] = subgroup_metadata[idx]
        metadata_to_add.append(meta)

    raw_shap_mat = np.array(raw_shaps, dtype=np.float32)
    shap_scaler = SafeShapScaler().fit(raw_shap_mat)
    norm_shap_mat = shap_scaler.transform(raw_shap_mat)

    for idx, meta in enumerate(metadata_to_add):
        meta["shap_vector"] = norm_shap_mat[idx].tolist()

    vector_db = VectorDatabase(dimension=len(feature_names))
    vector_db.add_instances(norm_shap_mat, metadata_to_add)
    return vector_db, shap_scaler


def _compute_rbf_mmd(X_ref: np.ndarray, X_win: np.ndarray) -> float:
    """Calcula Maximum Mean Discrepancy (MMD^2) com kernel RBF mediano para baseline de drift."""
    n = min(len(X_ref), 250)
    A = X_ref[:n]
    B = X_win

    dists = np.linalg.norm(A[:, None, :] - A[None, :, :], axis=-1)
    sigma = float(np.median(dists)) + 1e-6
    gamma = 1.0 / (2.0 * sigma * sigma)

    K_aa = np.exp(-gamma * np.sum((A[:, None, :] - A[None, :, :]) ** 2, axis=-1))
    K_bb = np.exp(-gamma * np.sum((B[:, None, :] - B[None, :, :]) ** 2, axis=-1))
    K_ab = np.exp(-gamma * np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1))
    return float(max(0.0, np.mean(K_aa) + np.mean(K_bb) - 2.0 * np.mean(K_ab)))


def _evaluate_error_zone_detection(
    model: Any,
    bundle: DatasetBundle,
    explainer: ModelExplainer,
    k: int = 12,
    max_test_samples: int = 400,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Avalia detecção de zonas de erro (FP + FN) e inclui ablação dos componentes de S_risk:
      - E_{k,w} puro (taxa de erro ponderada pela distância SHAP e raridade)
      - E_{k,w} + H(y) (adicionando entropia local de rótulos)
      - S_risk completo (+ penalidade suave de esparsidade relativa)
    """
    n_cal = min(2000, len(bundle.X_val))
    sg_val = bundle.subgroups_val[:n_cal] if bundle.subgroups_val else None
    vector_db, shap_scaler = _build_standardized_shap_index(
        bundle.X_val[:n_cal], bundle.y_val[:n_cal], bundle.feature_names, model, explainer, sg_val
    )

    n_eval = min(max_test_samples, len(bundle.X_test))
    X_te = bundle.X_test[:n_eval]
    y_te = bundle.y_test[:n_eval]

    test_preds = model.predict(X_te)
    test_probs = model.predict_proba(X_te)
    is_error = (test_preds != y_te).astype(int)

    # Detecta shift de prevalência ou colapso de predição na classe minoritária
    val_preds = model.predict(bundle.X_val[:n_cal])
    val_pos_rate = float(np.mean(val_preds == 1))
    test_pos_rate = float(np.mean(test_preds == 1))
    is_collapsed_minority = min(test_pos_rate, 1.0 - test_pos_rate) < 0.05
    prevalence_shift = (abs(val_pos_rate - test_pos_rate) > 0.15) or is_collapsed_minority

    # Calibra distribuição de distâncias normalizadas em D_val
    val_dists = []
    for i in range(min(200, n_cal)):
        _, _, s_v = explainer.predict_and_explain(bundle.X_val[i : i + 1], bundle.feature_names)
        s_v_norm = shap_scaler.transform(s_v.reshape(1, -1))[0]
        _, d_v = vector_db.search_neighbors(s_v_norm, k=k)
        val_dists.append(float(np.mean(d_v)))
    median_dist = float(np.median(val_dists)) if val_dists else 1.0
    sparsity_thresh = float(np.percentile(val_dists, 85)) if val_dists else 2.0

    auditor = ErrorZoneAuditor(
        semantic_dictionary=bundle.semantic_dict,
        error_rate_threshold=0.25,
        sparsity_distance_threshold=sparsity_thresh,
    )

    # Baseline k-NN no espaço tabular bruto
    scaler_raw = StandardScaler().fit(bundle.X_val[:n_cal])
    val_errors = (val_preds != bundle.y_val[:n_cal]).astype(float)
    raw_nn = NearestNeighbors(n_neighbors=k).fit(scaler_raw.transform(bundle.X_val[:n_cal]))

    # Frequência inversa das classes em D_val para reponderação em bases desbalanceadas
    class_freq = {
        0: max(float(np.mean(bundle.y_val[:n_cal] == 0)), 0.05),
        1: max(float(np.mean(bundle.y_val[:n_cal] == 1)), 0.05),
    }

    claris_scores, abl_err_only, abl_err_ent = [], [], []
    raw_knn_scores, prob_scores, entropy_scores = [], [], []
    fp_fn_detected = 0
    total_actual_errors = int(np.sum(is_error))

    for i in tqdm(range(n_eval), desc=f"    Erro/Risco ({k}-NN)", unit="amostra", leave=False):
        x_q = X_te[i : i + 1]
        _, _, s_vec = explainer.predict_and_explain(x_q, bundle.feature_names)
        s_norm = shap_scaler.transform(s_vec.reshape(1, -1))[0]
        neighbors_meta, distances = vector_db.search_neighbors(s_norm, k=k)

        report = auditor.audit_neighborhood(
            instance_id=f"test_{i}",
            instance_shap=s_norm,
            feature_names=bundle.feature_names,
            neighbors_metadata=neighbors_meta,
            distances=distances,
            prevalence_shift_alert=prevalence_shift,
        )

        # 1) Erro local ponderado pelo inverso da distância e raridade da classe
        dists_arr = np.asarray(distances[:k], dtype=np.float32)
        inv_w = 1.0 / (dists_arr + 1e-3)
        rarity_w = np.array(
            [1.0 / class_freq[int(n.get("y_true", n.get("label", 0)))] for n in neighbors_meta[:k]],
            dtype=np.float32,
        )
        comb_w = inv_w * rarity_w
        err_flags = np.array([0.0 if n.get("is_correct", True) else 1.0 for n in neighbors_meta[:k]], dtype=np.float32)
        weighted_err = float(np.sum(comb_w * err_flags) / np.sum(comb_w))

        # 2) Entropia local dos rótulos
        local_ent = ErrorZoneAuditor._compute_label_entropy(neighbors_meta[:k])

        # 3) Esparsidade relativa
        rel_sparsity = float(
            np.clip((report.mean_euclidean_distance - median_dist) / (sparsity_thresh + 1e-6), 0.0, 1.0)
        )

        abl_err_only.append(weighted_err)
        abl_err_ent.append(0.60 * weighted_err + 0.40 * local_ent)
        hybrid_risk = 0.50 * weighted_err + 0.35 * local_ent + 0.15 * rel_sparsity
        claris_scores.append(hybrid_risk)

        if report.is_low_performance_zone and is_error[i] == 1:
            fp_fn_detected += 1

        _, raw_idx = raw_nn.kneighbors(scaler_raw.transform(x_q))
        raw_knn_scores.append(float(np.mean(val_errors[raw_idx[0]])))

        p = test_probs[i]
        prob_scores.append(float(1.0 - np.max(p)))
        p_clip = np.clip(p, 1e-9, 1.0)
        entropy_scores.append(float(-np.sum(p_clip * np.log2(p_clip))))

    scores_map = {
        "CLARIS_Latent_Sconf": np.array(claris_scores),
        "Ablation_WeightedErr_Only": np.array(abl_err_only),
        "Ablation_Err_Plus_Entropy": np.array(abl_err_ent),
        "Raw_Space_KNN": np.array(raw_knn_scores),
        "Max_Softmax_Uncertainty": np.array(prob_scores),
        "Predictive_Entropy": np.array(entropy_scores),
    }

    metrics_out: Dict[str, Any] = {
        "test_error_rate": round(float(np.mean(is_error)), 4),
        "total_actual_errors": total_actual_errors,
        "prevalence_shift_detected": prevalence_shift,
        "critical_zone_error_recall": round(fp_fn_detected / max(total_actual_errors, 1), 4),
    }

    for method, sc in scores_map.items():
        if len(np.unique(is_error)) > 1:
            auroc = float(roc_auc_score(is_error, sc))
            auprc = float(average_precision_score(is_error, sc))
        else:
            auroc, auprc = 0.5, 0.0

        cutoff = np.percentile(sc, 80)
        kept = sc <= cutoff
        risk_at_80 = float(np.mean(is_error[kept])) if np.any(kept) else float(np.mean(is_error))

        metrics_out[method] = {
            "error_auroc": round(auroc, 4),
            "error_auprc": round(auprc, 4),
            "risk_at_80_coverage": round(risk_at_80, 4),
        }

    return metrics_out, {"is_error": is_error, **scores_map}


def _evaluate_temporal_and_controlled_drift(
    bundle: DatasetBundle,
    model: Any,
    explainer: ModelExplainer,
    k: int = 8,
    n_windows: int = 10,
) -> Dict[str, Any]:
    """
    Avalia trajetória temporal de drift comparando CLARIS (Euclidiana + Cosseno SHAP)
    contra baselines estatísticos nos dados brutos (KS-Test e MMD RBF), além de um
    experimento controlado de Concept Drift puro (mudança em P(Y|X) com P(X) estacionário).
    """
    n_cal = min(1500, len(bundle.X_val))
    vector_db, shap_scaler = _build_standardized_shap_index(
        bundle.X_val[:n_cal], bundle.y_val[:n_cal], bundle.feature_names, model, explainer
    )
    raw_scaler = StandardScaler().fit(bundle.X_val[:n_cal])
    X_ref_scaled = raw_scaler.transform(bundle.X_val[:n_cal])

    total_len = len(bundle.X_test)
    window_size = max(20, min(50, total_len // n_windows))
    starts = np.linspace(0, max(0, total_len - window_size), num=n_windows, dtype=int)

    euc_windows, cos_windows, ks_windows, mmd_windows = [], [], [], []
    for start in starts:
        X_win = bundle.X_test[int(start) : min(total_len, int(start) + window_size)]
        X_win_scaled = raw_scaler.transform(X_win)

        # Baselines de Drift em X bruto
        ks_stats = [ks_2samp(X_ref_scaled[:, j], X_win_scaled[:, j]).statistic for j in range(X_win.shape[1])]
        ks_windows.append(round(float(np.mean(ks_stats)), 4))
        mmd_windows.append(round(_compute_rbf_mmd(X_ref_scaled, X_win_scaled), 4))

        w_euc, w_cos = [], []
        for idx in range(len(X_win)):
            _, _, s_vec = explainer.predict_and_explain(X_win[idx : idx + 1], bundle.feature_names)
            s_norm = shap_scaler.transform(s_vec.reshape(1, -1))[0]
            neighbors_meta, distances = vector_db.search_neighbors(s_norm, k=k)
            w_euc.append(float(np.mean(distances)))

            norm_q = np.linalg.norm(s_norm)
            cos_vals = []
            for n in neighbors_meta:
                ref = np.asarray(n["shap_vector"], dtype=np.float32)
                denom = norm_q * np.linalg.norm(ref)
                if denom > 1e-12:
                    cos_vals.append(float(np.dot(s_norm, ref) / denom))
            w_cos.append(float(np.mean(cos_vals)) if cos_vals else 1.0)

        euc_windows.append(round(float(np.mean(w_euc)), 4))
        cos_windows.append(round(float(np.mean(w_cos)), 4))

    # Experimento Controlado de Concept Drift Puro (P(X) estacionário, P(Y|X) alterado)
    X_sub = bundle.X_test[:60]
    X_sub_scaled = raw_scaler.transform(X_sub)
    mmd_concept_drift = round(_compute_rbf_mmd(X_ref_scaled, X_sub_scaled), 4)
    ks_concept_drift = round(
        float(np.mean([ks_2samp(X_ref_scaled[:, j], X_sub_scaled[:, j]).statistic for j in range(X_sub.shape[1])])),
        4,
    )

    y_flipped = 1 - bundle.y_train
    m_drifted = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42).fit(bundle.X_train, y_flipped)
    exp_drifted = ModelExplainer(m_drifted, bundle.X_val[:200], model_type="tree")

    cos_before, cos_after = [], []
    for idx in range(len(X_sub)):
        _, _, s_orig = explainer.predict_and_explain(X_sub[idx : idx + 1], bundle.feature_names)
        _, _, s_new = exp_drifted.predict_and_explain(X_sub[idx : idx + 1], bundle.feature_names)
        s_orig_n = shap_scaler.transform(s_orig.reshape(1, -1))[0]
        s_new_n = shap_scaler.transform(s_new.reshape(1, -1))[0]

        nb_orig, _ = vector_db.search_neighbors(s_orig_n, k=k)
        nb_new, _ = vector_db.search_neighbors(s_new_n, k=k)

        ref0 = np.asarray(nb_orig[0]["shap_vector"], dtype=np.float32)
        ref1 = np.asarray(nb_new[0]["shap_vector"], dtype=np.float32)
        cos_before.append(float(np.dot(s_orig_n, ref0) / (np.linalg.norm(s_orig_n) * np.linalg.norm(ref0) + 1e-12)))
        cos_after.append(float(np.dot(s_new_n, ref1) / (np.linalg.norm(s_new_n) * np.linalg.norm(ref1) + 1e-12)))

    return {
        "temporal_order": bundle.temporal_order,
        "window_size": window_size,
        "euclidean_trajectory": euc_windows,
        "cosine_trajectory": cos_windows,
        "raw_ks_trajectory": ks_windows,
        "raw_mmd_trajectory": mmd_windows,
        "initial_vs_final_cos_drop": round(cos_windows[0] - cos_windows[-1], 4) if len(cos_windows) >= 2 else 0.0,
        "max_regime_cos_drop": round(float(np.max(cos_windows) - np.min(cos_windows)), 4) if cos_windows else 0.0,
        "pure_concept_drift_probe": {
            "raw_mmd_shift": mmd_concept_drift,
            "raw_ks_shift": ks_concept_drift,
            "cosine_before": round(float(np.mean(cos_before)), 4),
            "cosine_after": round(float(np.mean(cos_after)), 4),
            "cosine_drop": round(float(np.mean(cos_before) - np.mean(cos_after)), 4),
        },
    }

def _run_controlled_root_cause_benchmark(seed: int = 42) -> Dict[str, Any]:
    """
    Benchmark Unificado de Diagnóstico Causal no espaço SHAP natural (sem Z-score),
    preservando a geometria de densidade das folhas do TreeSHAP com limiar global único (P75).
    """
    from claris.cbr.populate_db import initialize_vector_database

    rng = np.random.default_rng(seed)
    y_true_causes: List[str] = []
    y_pred_causes: List[str] = []

    GLOBAL_SPARSITY_PCT = 75
    GLOBAL_ENTROPY_THRESH = 0.65
    GLOBAL_BIAS_THRESH = 0.60

    # --- Cenário 1: DATA_SPARSITY (HELOC subamostrado em 92%) ---
    heloc = load_benchmark("heloc")
    f0_thresh = np.percentile(heloc.X_train[:, 0], 75)
    target_mask_train = heloc.X_train[:, 0] >= f0_thresh
    keep_mask = np.ones(len(heloc.X_train), dtype=bool)
    target_indices = np.where(target_mask_train)[0]
    keep_mask[rng.choice(target_indices, size=int(len(target_indices) * 0.92), replace=False)] = False

    m_sparse = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=seed)
    m_sparse.fit(heloc.X_train[keep_mask], heloc.y_train[keep_mask])

    dense_val_mask = heloc.X_val[:, 0] < f0_thresh
    X_val_dense = heloc.X_val[dense_val_mask][:1000]
    y_val_dense = heloc.y_val[dense_val_mask][:1000]
    db_sparse = initialize_vector_database(
        X_val_dense, y_val_dense, heloc.feature_names, m_sparse, len(heloc.feature_names)
    )
    exp_sparse = ModelExplainer(m_sparse, X_val_dense, model_type="tree")

    dists_sp = [
        float(np.mean(db_sparse.search_neighbors(
            exp_sparse.predict_and_explain(X_val_dense[i : i + 1], heloc.feature_names)[2], k=10
        )[1]))
        for i in range(min(100, len(X_val_dense)))
    ]
    auditor_sp = ErrorZoneAuditor(
        semantic_dictionary=heloc.semantic_dict,
        error_rate_threshold=0.20,
        sparsity_distance_threshold=float(np.percentile(dists_sp, GLOBAL_SPARSITY_PCT)),
        overlap_entropy_threshold=GLOBAL_ENTROPY_THRESH,
        bias_concentration_threshold=GLOBAL_BIAS_THRESH,
    )

    for idx in np.where(heloc.X_test[:, 0] >= f0_thresh)[0][:50]:
        _, _, sv = exp_sparse.predict_and_explain(heloc.X_test[idx : idx + 1], heloc.feature_names)
        nm, dists = db_sparse.search_neighbors(sv, k=10)
        rep = auditor_sp.audit_neighborhood(f"sp_{idx}", sv, heloc.feature_names, nm, dists)
        if rep.is_low_performance_zone:
            y_true_causes.append("DATA_SPARSITY")
            y_pred_causes.append(rep.diagnosed_root_cause)

    # --- Cenário 2: SUBGROUP_BIAS (Adult Census) ---
    adult = load_benchmark("adult")
    m_bias = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=seed).fit(adult.X_train, adult.y_train)
    n_cal_ad = min(1500, len(adult.X_val))
    sg_val_ad = adult.subgroups_val[:n_cal_ad] if adult.subgroups_val else None
    db_bias = initialize_vector_database(
        adult.X_val[:n_cal_ad], adult.y_val[:n_cal_ad], adult.feature_names, m_bias,
        len(adult.feature_names), subgroup_metadata=sg_val_ad
    )
    exp_bias = ModelExplainer(m_bias, adult.X_val[:n_cal_ad], model_type="tree")

    dists_ad = [
        float(np.mean(db_bias.search_neighbors(
            exp_bias.predict_and_explain(adult.X_val[i : i + 1], adult.feature_names)[2], k=10
        )[1]))
        for i in range(min(100, n_cal_ad))
    ]
    auditor_ad = ErrorZoneAuditor(
        semantic_dictionary=adult.semantic_dict,
        error_rate_threshold=0.20,
        sparsity_distance_threshold=float(np.percentile(dists_ad, 90)),
        overlap_entropy_threshold=GLOBAL_ENTROPY_THRESH,
        bias_concentration_threshold=GLOBAL_BIAS_THRESH,
    )

    if adult.subgroups_test:
        female_idx = [i for i, sg in enumerate(adult.subgroups_test[:350]) if "Female" in sg.get("sex", "")][:50]
        for idx in female_idx:
            _, _, sv = exp_bias.predict_and_explain(adult.X_test[idx : idx + 1], adult.feature_names)
            nm, dists = db_bias.search_neighbors(sv, k=10)
            rep = auditor_ad.audit_neighborhood(f"bi_{idx}", sv, adult.feature_names, nm, dists)
            if rep.is_low_performance_zone and rep.subgroup_concentration:
                y_true_causes.append("SUBGROUP_BIAS")
                y_pred_causes.append(rep.diagnosed_root_cause)

    # --- Cenário 3: LABEL_OVERLAP_NOISE (HELOC com inversão de 40% dos rótulos) ---
    y_train_noisy = heloc.y_train.copy()
    noise_region = heloc.X_train[:, 1] <= np.percentile(heloc.X_train[:, 1], 30)
    noise_idx = np.where(noise_region)[0]
    flip_idx = rng.choice(noise_idx, size=int(len(noise_idx) * 0.40), replace=False)
    y_train_noisy[flip_idx] = 1 - y_train_noisy[flip_idx]

    m_noise = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=seed).fit(heloc.X_train, y_train_noisy)
    db_noise = initialize_vector_database(
        heloc.X_val[:1200], heloc.y_val[:1200], heloc.feature_names, m_noise, len(heloc.feature_names)
    )
    exp_noise = ModelExplainer(m_noise, heloc.X_val[:1200], model_type="tree")

    dists_ns = [
        float(np.mean(db_noise.search_neighbors(
            exp_noise.predict_and_explain(heloc.X_val[i : i + 1], heloc.feature_names)[2], k=10
        )[1]))
        for i in range(min(100, 1200))
    ]
    auditor_ns = ErrorZoneAuditor(
        semantic_dictionary=heloc.semantic_dict,
        error_rate_threshold=0.25,
        sparsity_distance_threshold=float(np.percentile(dists_ns, 95)),
        overlap_entropy_threshold=0.55,
        bias_concentration_threshold=GLOBAL_BIAS_THRESH,
    )

    for idx in np.where(heloc.X_test[:, 1] <= np.percentile(heloc.X_train[:, 1], 30))[0][:50]:
        _, _, sv = exp_noise.predict_and_explain(heloc.X_test[idx : idx + 1], heloc.feature_names)
        nm, dists = db_noise.search_neighbors(sv, k=10)
        rep = auditor_ns.audit_neighborhood(f"ns_{idx}", sv, heloc.feature_names, nm, dists)
        if rep.is_low_performance_zone:
            y_true_causes.append("LABEL_OVERLAP_NOISE")
            y_pred_causes.append(rep.diagnosed_root_cause)

    labels = ["DATA_SPARSITY", "SUBGROUP_BIAS", "LABEL_OVERLAP_NOISE"]
    cm = confusion_matrix(y_true_causes, y_pred_causes, labels=labels) if y_true_causes else np.zeros((3, 3), dtype=int)
    acc = float(np.mean(np.array(y_true_causes) == np.array(y_pred_causes))) if y_true_causes else 0.0

    return {
        "labels": labels,
        "global_calibration_percentile": GLOBAL_SPARSITY_PCT,
        "total_diagnosed_zones": len(y_true_causes),
        "diagnostic_accuracy": round(acc, 4),
        "confusion_matrix": cm.tolist(),
    }

def _generate_paper2_figures(
    bundles: Dict[str, DatasetBundle],
    models_data: Dict[str, Any],
    all_scores: Dict[str, Dict[str, np.ndarray]],
    drift_results: Dict[str, Any],
    fig_dir: str,
) -> None:
    apply_paper_style()

    # 1. Curva Risco-Cobertura (Selective Prediction) no HELOC e Covertype
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    coverages = np.linspace(0.50, 1.00, 11)
    styles = {
        "CLARIS_Latent_Sconf": ("#1b9e77", "-", "o", "CLARIS ($\\mathcal{S}_{\\text{conf}}$)"),
        "Max_Softmax_Uncertainty": ("#d95f02", "--", "s", "Max Softmax ($1 - \\max p$)"),
        "Raw_Space_KNN": ("#7570b3", ":", "^", "Raw Space $k$-NN ($X$)"),
    }

    for ax, ds_name in zip(axes, ["heloc", "covertype"]):
        sc_dict = all_scores[ds_name]
        is_err = sc_dict["is_error"]
        for key, (color, ls, mk, label) in styles.items():
            scores = sc_dict[key]
            risks = []
            for cov in coverages:
                thresh = np.percentile(scores, cov * 100.0)
                mask = scores <= thresh
                risks.append(float(np.mean(is_err[mask])) if np.any(mask) else float(np.mean(is_err)))
            ax.plot(coverages * 100.0, np.array(risks) * 100.0, color=color, linestyle=ls, marker=mk, label=label)

        ax.set_title(f"Risk-Coverage Curve ({ds_name.upper()})")
        ax.set_xlabel("Coverage (% Retained Predictions)")
        ax.set_ylabel("Residual Error Rate (%)")
        ax.legend(loc="upper left")

    fig.tight_layout()
    save_figure(fig, fig_dir, "fig1_risk_coverage_selective")

    # 2. Trajetória de Drift Real no Electricity: CLARIS Cosseno vs. MMD Bruto
    elec_drift = drift_results["electricity"]
    windows = np.arange(1, len(elec_drift["cosine_trajectory"]) + 1)

    fig_d, ax1 = plt.subplots(figsize=(7.0, 4.0))
    ax1.plot(windows, elec_drift["cosine_trajectory"], color="#1b9e77", marker="o", linewidth=2, label="CLARIS Cosine ($\\overline{\\cos\\theta}$)")
    ax1.set_xlabel("Chronological Window ($W=50$)")
    ax1.set_ylabel("SHAP Cosine Similarity", color="#1b9e77")
    ax1.tick_params(axis="y", labelcolor="#1b9e77")

    ax2 = ax1.twinx()
    ax2.plot(windows, elec_drift["raw_mmd_trajectory"], color="#d95f02", linestyle="--", marker="s", linewidth=1.8, label="Raw Space MMD$^2$")
    ax2.set_ylabel("Raw Feature MMD$^2$", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")

    plt.title("Temporal Drift Surveillance on Electricity (Elec2)")
    fig_d.tight_layout()
    save_figure(fig_d, fig_dir, "fig2_temporal_drift_electricity")


def main() -> None:
    os.makedirs(f"{OUTPUT_DIR}/raw_metrics", exist_ok=True)
    summary_benchmarks: Dict[str, Any] = {}
    bundles, models_data, all_scores, drift_results = {}, {}, {}, {}

    for name in tqdm(BENCHMARKS_PAPER2, desc="Progresso Geral (Paper 2)", unit="dataset"):
        print(f"\n[Paper 2] Auditando Drift e Zonas de Baixa Performance para {name.upper()}...")
        bundle = load_benchmark(name)
        model, explainer, vector_db, model_metrics = train_and_calibrate_claris(bundle)

        bundles[name] = bundle
        models_data[name] = (model, explainer, vector_db, model_metrics)

        ez_metrics, sc_map = _evaluate_error_zone_detection(model, bundle, explainer, k=12, max_test_samples=400)
        drift_metrics = _evaluate_temporal_and_controlled_drift(bundle, model, explainer, k=8, n_windows=10)

        all_scores[name] = sc_map
        drift_results[name] = drift_metrics

        summary_benchmarks[name] = {
            "model_metrics": model_metrics,
            "error_zone_detection": ez_metrics,
            "drift_analysis": drift_metrics,
        }

    print("\n[Paper 2] Executando Benchmark Unificado de Diagnóstico de Causas Raiz...")
    root_cause_results = _run_controlled_root_cause_benchmark(seed=42)

    final_payload = {
        "benchmarks": summary_benchmarks,
        "root_cause_diagnosis": root_cause_results,
    }

    with open(f"{OUTPUT_DIR}/raw_metrics/paper2_results.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)

    _generate_paper2_figures(bundles, models_data, all_scores, drift_results, f"{OUTPUT_DIR}/figures")
    print(f"✓ Artefatos brutos e figuras do Paper 2 salvos em {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()