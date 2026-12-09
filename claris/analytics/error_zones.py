import numpy as np
from collections import Counter
from typing import List, Dict, Any, Optional
from claris.analytics.contracts import ErrorZoneReport, RootCauseType


class ErrorZoneAuditor:
    def __init__(
        self,
        semantic_dictionary: Optional[Dict[str, str]] = None,
        error_rate_threshold: float = 0.25,
        sparsity_distance_threshold: float = 2.0,
        overlap_cosine_threshold: float = 0.85,
        overlap_entropy_threshold: float = 0.55,
        bias_concentration_threshold: float = 0.60,
    ):
        self.semantic_dictionary = semantic_dictionary or {}
        self.error_rate_threshold = error_rate_threshold
        self.sparsity_distance_threshold = sparsity_distance_threshold
        self.overlap_cosine_threshold = overlap_cosine_threshold
        self.overlap_entropy_threshold = overlap_entropy_threshold
        self.bias_concentration_threshold = bias_concentration_threshold

    @staticmethod
    def _compute_label_entropy(neighbors_metadata: List[Dict[str, Any]]) -> float:
        """Calcula a entropia de Shannon normalizada [0, 1] dos rótulos reais (y_true) na vizinhança."""
        labels = [n.get("y_true", n.get("label")) for n in neighbors_metadata if "y_true" in n or "label" in n]
        if len(labels) <= 1:
            return 0.0
        counts = np.array(list(Counter(labels).values()), dtype=np.float64)
        probs = counts / np.sum(counts)
        if len(probs) <= 1:
            return 0.0
        entropy = -np.sum(probs * np.log2(probs + 1e-12))
        max_entropy = np.log2(len(probs))
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    def audit_neighborhood(
        self,
        instance_id: str,
        instance_shap: np.ndarray,
        feature_names: List[str],
        neighbors_metadata: List[Dict[str, Any]],
        distances: List[float],
        prevalence_shift_alert: bool = False,
    ) -> ErrorZoneReport:
        k = len(neighbors_metadata)
        if k == 0:
            return ErrorZoneReport(
                instance_id=instance_id,
                is_low_performance_zone=True,
                local_error_rate=1.0,
                local_fp_rate=0.0,
                local_fn_rate=0.0,
                mean_euclidean_distance=float("inf"),
                mean_cosine_similarity=0.0,
                diagnosed_root_cause="DATA_SPARSITY",
            )

        # Ponderação por raridade de classe para mitigar desbalanceamento extremo
        class_counts = Counter(int(n.get("y_true", n.get("label", 0))) for n in neighbors_metadata)
        weights = np.array(
            [1.0 / max(class_counts[int(n.get("y_true", n.get("label", 0)))], 1) for n in neighbors_metadata],
            dtype=np.float64,
        )
        weights /= np.sum(weights)

        err_flags = np.array([0.0 if n.get("is_correct", True) else 1.0 for n in neighbors_metadata], dtype=np.float64)
        fp_flags = np.array([1.0 if n.get("outcome_type") == "FP" else 0.0 for n in neighbors_metadata], dtype=np.float64)
        fn_flags = np.array([1.0 if n.get("outcome_type") == "FN" else 0.0 for n in neighbors_metadata], dtype=np.float64)

        raw_error_rate = float(np.mean(err_flags))
        weighted_error_rate = float(np.sum(weights * err_flags))
        local_error_rate = max(raw_error_rate, weighted_error_rate) if prevalence_shift_alert else raw_error_rate

        local_fp_rate = float(np.mean(fp_flags))
        local_fn_rate = float(np.mean(fn_flags))
        mean_d_e = float(np.mean(distances[:k])) if distances else 0.0

        norm_q = np.linalg.norm(instance_shap)
        cosines = []
        for n in neighbors_metadata:
            ref_vec = n.get("shap_vector")
            if ref_vec is not None and norm_q > 1e-12:
                ref_arr = np.asarray(ref_vec, dtype=np.float32)
                norm_r = np.linalg.norm(ref_arr)
                if norm_r > 1e-12:
                    cosines.append(float(np.dot(instance_shap, ref_arr) / (norm_q * norm_r)))
        mean_cos = float(np.mean(cosines)) if cosines else 1.0
        label_entropy = self._compute_label_entropy(neighbors_metadata)

        is_low_perf = (local_error_rate >= self.error_rate_threshold) or (
            prevalence_shift_alert and label_entropy >= self.overlap_entropy_threshold
        )

        errors = [n for n in neighbors_metadata if not n.get("is_correct", True)]
        dominant_features: List[str] = []
        if errors:
            err_shaps = np.array([e["shap_vector"] for e in errors if "shap_vector" in e])
            if err_shaps.size > 0:
                mean_abs_err = np.mean(np.abs(err_shaps), axis=0)
                top_idx = np.argsort(mean_abs_err)[::-1][:3]
                dominant_features = [
                    self.semantic_dictionary.get(feature_names[i], feature_names[i])
                    for i in top_idx
                ]

        subgroup_alert: Optional[str] = None
        if errors:
            subgroup_counts: Counter = Counter()
            for e in errors:
                for sg_key, sg_val in e.get("subgroups", {}).items():
                    subgroup_counts[f"{sg_key}={sg_val}"] += 1
            if subgroup_counts:
                top_sg, count = subgroup_counts.most_common(1)[0]
                if (count / len(errors)) >= self.bias_concentration_threshold:
                    subgroup_alert = f"{top_sg} ({count / len(errors):.0%} dos erros locais)"

        # Diagnóstico causal hierárquico com limiar único calibrado em D_val
        root_cause: RootCauseType = "STABLE_REGION"
        if is_low_perf:
            if mean_d_e > self.sparsity_distance_threshold:
                root_cause = "DATA_SPARSITY"
            elif subgroup_alert is not None:
                root_cause = "SUBGROUP_BIAS"
            elif label_entropy >= self.overlap_entropy_threshold and mean_cos >= self.overlap_cosine_threshold:
                root_cause = "LABEL_OVERLAP_NOISE"
            elif label_entropy >= self.overlap_entropy_threshold:
                root_cause = "LABEL_OVERLAP_NOISE"
            else:
                root_cause = "DATA_SPARSITY"

        return ErrorZoneReport(
            instance_id=instance_id,
            is_low_performance_zone=is_low_perf,
            local_error_rate=round(local_error_rate, 4),
            local_fp_rate=round(local_fp_rate, 4),
            local_fn_rate=round(local_fn_rate, 4),
            mean_euclidean_distance=round(mean_d_e, 4),
            mean_cosine_similarity=round(mean_cos, 4),
            diagnosed_root_cause=root_cause,
            dominant_error_features=dominant_features,
            subgroup_concentration=subgroup_alert,
        )