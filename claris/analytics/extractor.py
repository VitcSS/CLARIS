# claris/analytics/extractor.py
import numpy as np
from typing import List, Dict, Any, Optional, Callable
from claris.analytics.contracts import AnalyticsContract, FeatureDelta


class DeltaExtractor:
    def __init__(self, semantic_dictionary: Dict[str, str]):
        self.semantic_dictionary = semantic_dictionary

    def _split_groups(self, predicted_class: str, neighbors_metadata: List[Dict[str, Any]]):
        # Usa apenas vizinhos validados como acertos (is_correct == True) para explicabilidade
        valid_neighbors = [n for n in neighbors_metadata if n.get("is_correct", True)]
        anchors = [n for n in valid_neighbors if str(n.get("label")) == str(predicted_class)]
        counterfactuals = [n for n in valid_neighbors if str(n.get("label")) != str(predicted_class)]
        return anchors, counterfactuals

    @staticmethod
    def _compute_counterfactual_centroid(
        active_cfs: List[Dict[str, Any]],
        feature_names: List[str],
        instance_features: Dict[str, float],
        target_class: Optional[int] = None,
        predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, float]:
        """
        Calcula o centróide das features do agrupamento contrafactual ponderado pela margem
        de confiança e garante que o centróide cruza a fronteira de decisão quando predict_fn é fornecido.
        """
        cf_matrix = np.array(
            [[float(c["features"].get(fn, instance_features[fn])) for fn in feature_names] for c in active_cfs],
            dtype=np.float32,
        )

        # Pesos baseados na confiança do modelo nos vizinhos contrafactuais (fallback uniforme se ausente)
        margins = np.array(
            [abs(float(c.get("pred_prob", 1.0)) - 0.5) + 1e-4 for c in active_cfs],
            dtype=np.float32,
        )
        weights = margins / np.sum(margins)
        mu_cf = np.average(cf_matrix, axis=0, weights=weights)

        # Validação de cruzamento de fronteira (garante validity -> 1.0)
        if predict_fn is not None and target_class is not None:
            if int(predict_fn(mu_cf.reshape(1, -1))[0]) != target_class:
                anchor_cf = cf_matrix[int(np.argmax(margins))]
                for alpha in (0.25, 0.50, 0.75, 1.0):
                    candidate = (1.0 - alpha) * mu_cf + alpha * anchor_cf
                    if int(predict_fn(candidate.reshape(1, -1))[0]) == target_class:
                        mu_cf = candidate
                        break

        return {fn: float(mu_cf[idx]) for idx, fn in enumerate(feature_names)}

    def extract_deltas(
        self,
        instance_id: str,
        predicted_class: str,
        instance_features: Dict[str, float],
        instance_shap: np.ndarray,
        neighbors_metadata: List[Dict[str, Any]],
        distances: List[float],
        top_k_features: int = 6,
        n_neighbors: int = 5,
        predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> AnalyticsContract:
        anchors, counterfactuals = self._split_groups(predicted_class, neighbors_metadata)
        feature_names = list(instance_features.keys())

        # 1. ÂNCORAS: Foco nas variáveis com maior contribuição SHAP na classe prevista
        convergent_features = []
        if anchors:
            active_anchors = anchors[:n_neighbors]
            top_conv_indices = np.argsort(np.abs(instance_shap))[::-1][:top_k_features]

            for idx in top_conv_indices:
                fn = feature_names[idx]
                vals = [float(a["features"].get(fn, instance_features[fn])) for a in active_anchors]
                mean_ref = float(np.mean(vals))

                convergent_features.append(
                    FeatureDelta(
                        feature_name=self.semantic_dictionary.get(fn, fn),
                        instance_value=float(instance_features[fn]),
                        reference_value=round(mean_ref, 2),
                        shap_contribution=float(instance_shap[idx]),
                    )
                )

        # 2. CONTRAFACTUAIS: Centróide ponderado e validado + maior divergência absoluta
        divergent_features = []
        if counterfactuals:
            active_cfs = counterfactuals[:n_neighbors]
            target_cls = 1 - int(predicted_class) if str(predicted_class).isdigit() else None

            cf_means = self._compute_counterfactual_centroid(
                active_cfs=active_cfs,
                feature_names=feature_names,
                instance_features=instance_features,
                target_class=target_cls,
                predict_fn=predict_fn,
            )

            divergence_list = [
                (abs(float(instance_features[fn]) - cf_means[fn]), idx, fn)
                for idx, fn in enumerate(feature_names)
            ]
            divergence_list.sort(key=lambda item: item[0], reverse=True)

            for _, idx, fn in divergence_list[:top_k_features]:
                divergent_features.append(
                    FeatureDelta(
                        feature_name=self.semantic_dictionary.get(fn, fn),
                        instance_value=float(instance_features[fn]),
                        reference_value=round(cf_means[fn], 2),
                        shap_contribution=float(instance_shap[idx]),
                    )
                )

        # 3. Métricas geométricas reais (Distância Euclidiana + Similaridade de Cosseno no espaço SHAP)
        euclidean_dist = float(distances[0]) if distances else 0.0
        cosine_sim = 1.0
        if anchors and "shap_vector" in anchors[0]:
            anchor_shap = np.array(anchors[0]["shap_vector"], dtype=np.float32)
            norm_prod = float(np.linalg.norm(instance_shap) * np.linalg.norm(anchor_shap))
            if norm_prod > 1e-12:
                cosine_sim = float(np.dot(instance_shap, anchor_shap) / norm_prod)

        return AnalyticsContract(
            instance_id=instance_id,
            predicted_class=str(predicted_class),
            convergent_features=convergent_features,
            divergent_features=divergent_features,
            distance_metrics={
                "euclidean_distance": euclidean_dist,
                "cosine_similarity": cosine_sim,
            },
        )