import os
import re
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Any
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from benchmarks.common.data_loaders import load_benchmark
from benchmarks.common.model_factory import train_and_calibrate_claris
from benchmarks.common.plot_styles import apply_paper_style, save_figure
from claris.analytics.extractor import DeltaExtractor
from claris.analytics.contracts import AnalyticsContract
from claris.nlg.llm_adapter import LLMAdapter

BENCHMARKS_PAPER1 = ["heloc", "heart", "adult", "german"]
OUTPUT_DIR = "artifacts/paper1_xai_contracts"


def _measure_latency(
    X_test: np.ndarray,
    feature_names: List[str],
    explainer: Any,
    vector_db: Any,
    extractor: DeltaExtractor,
    n_runs: int = 100,
) -> Dict[str, float]:
    n_eval = min(n_runs, len(X_test))
    shap_times, hnsw_times, ext_times = [], [], []

    for i in range(n_eval):
        x_q = X_test[i].reshape(1, -1)

        t0 = time.perf_counter()
        pred_cls, feat_dict, s_vec = explainer.predict_and_explain(x_q, feature_names)
        t1 = time.perf_counter()

        neighbors_meta, distances = vector_db.search_neighbors(s_vec, k=12)
        t2 = time.perf_counter()

        _ = extractor.extract_deltas(
            instance_id=f"lat_{i}",
            predicted_class=str(pred_cls),
            instance_features=feat_dict,
            instance_shap=s_vec,
            neighbors_metadata=neighbors_meta,
            distances=distances,
            n_neighbors=5,
        )
        t3 = time.perf_counter()

        shap_times.append((t1 - t0) * 1000.0)
        hnsw_times.append((t2 - t1) * 1000.0)
        ext_times.append((t3 - t2) * 1000.0)

    total_times = np.array(shap_times) + np.array(hnsw_times) + np.array(ext_times)
    return {
        "shap_mean_ms": round(float(np.mean(shap_times)), 3),
        "shap_std_ms": round(float(np.std(shap_times)), 3),
        "hnsw_mean_ms": round(float(np.mean(hnsw_times)), 3),
        "hnsw_std_ms": round(float(np.std(hnsw_times)), 3),
        "extractor_mean_ms": round(float(np.mean(ext_times)), 3),
        "extractor_std_ms": round(float(np.std(ext_times)), 3),
        "total_mean_ms": round(float(np.mean(total_times)), 3),
    }


def _evaluate_counterfactual_quality(
    model: Any,
    X_val: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    explainer: Any,
    vector_db: Any,
    n_samples: int = 100,
) -> Dict[str, Dict[str, float]]:
    """
    Avalia Validity, Proximity (L2 normalizada) e Manifold Plausibility comparando:
      - Classic CBR (N=1)
      - CLARIS Centroid (N=5) ponderado pela margem e validado na fronteira
    """
    scaler = StandardScaler().fit(X_val)
    X_val_scaled = scaler.transform(X_val)
    nn_manifold = NearestNeighbors(n_neighbors=1).fit(X_val_scaled)

    results = {}
    for mode_name, n_cf in [("Classic_CBR_N1", 1), ("CLARIS_Centroid_N5", 5)]:
        valid_flags, proximities, plausibilities = [], [], []
        n_eval = min(n_samples, len(X_test))

        for i in range(n_eval):
            x_q = X_test[i].reshape(1, -1)
            pred_cls, _, s_vec = explainer.predict_and_explain(x_q, feature_names)
            neighbors_meta, _ = vector_db.search_neighbors(s_vec, k=15)

            cf_neighbors = [
                n
                for n in neighbors_meta
                if n.get("is_correct", True) and str(n.get("label")) != str(pred_cls)
            ][:n_cf]

            if not cf_neighbors:
                continue

            cf_matrix = np.array(
                [[float(c["features"][fn]) for fn in feature_names] for c in cf_neighbors],
                dtype=np.float32,
            )

            # Ponderação pela margem de confiança + verificação de fronteira
            cf_probs = np.max(model.predict_proba(cf_matrix), axis=1)
            margins = np.abs(cf_probs - 0.5) + 1e-4
            weights = margins / np.sum(margins)
            mu_cf = np.average(cf_matrix, axis=0, weights=weights)

            target_cls = 1 - int(pred_cls)
            if int(model.predict(mu_cf.reshape(1, -1))[0]) != target_cls:
                anchor_cf = cf_matrix[int(np.argmax(margins))]
                for alpha in (0.25, 0.50, 0.75, 1.0):
                    candidate = (1.0 - alpha) * mu_cf + alpha * anchor_cf
                    if int(model.predict(candidate.reshape(1, -1))[0]) == target_cls:
                        mu_cf = candidate
                        break

            mu_cf_2d = mu_cf.reshape(1, -1)

            # 1. Validity
            cf_pred = int(model.predict(mu_cf_2d)[0])
            valid_flags.append(1.0 if cf_pred == target_cls else 0.0)

            # 2. Proximity (L2 padronizada)
            q_scaled = scaler.transform(x_q)
            cf_scaled = scaler.transform(mu_cf_2d)
            proximities.append(float(np.linalg.norm(q_scaled - cf_scaled)))

            # 3. Manifold Plausibility
            dist_manifold, _ = nn_manifold.kneighbors(cf_scaled)
            plausibilities.append(float(dist_manifold[0][0]))

        results[mode_name] = {
            "validity": round(float(np.mean(valid_flags)) if valid_flags else 0.0, 4),
            "proximity_l2": round(float(np.mean(proximities)) if proximities else 0.0, 4),
            "plausibility_dist": round(float(np.mean(plausibilities)) if plausibilities else 0.0, 4),
        }

    return results


def _evaluate_shap_vs_raw_purity(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    explainer: Any,
    vector_db: Any,
    k: int = 8,
    n_samples: int = 100,
) -> Dict[str, float]:
    """
    Ablação do Espaço Latente: compara a pureza de classe da vizinhança k-NN
    no espaço SHAP (S_conf) versus no espaço tabular bruto padronizado (X).
    """
    scaler = StandardScaler().fit(X_val)
    raw_nn = NearestNeighbors(n_neighbors=k).fit(scaler.transform(X_val))

    shap_purities, raw_purities = [], []
    n_eval = min(n_samples, len(X_test))

    for i in range(n_eval):
        x_q = X_test[i].reshape(1, -1)
        y_true = int(y_test[i])
        _, _, s_vec = explainer.predict_and_explain(x_q, feature_names)

        # Pureza no espaço SHAP (visão filtrada)
        neighbors_meta, _ = vector_db.search_neighbors(s_vec, k=k * 2)
        trusted = [n for n in neighbors_meta if n.get("is_correct", True)][:k]
        if trusted:
            shap_purities.append(
                np.mean([1.0 if int(n["label"]) == y_true else 0.0 for n in trusted])
            )

        # Pureza no espaço bruto padronizado
        _, raw_idx = raw_nn.kneighbors(scaler.transform(x_q))
        raw_labels = y_val[raw_idx[0]]
        raw_purities.append(float(np.mean(raw_labels == y_true)))

    return {
        "shap_space_purity": round(float(np.mean(shap_purities)), 4),
        "raw_space_purity": round(float(np.mean(raw_purities)), 4),
        "purity_gain": round(float(np.mean(shap_purities) - np.mean(raw_purities)), 4),
    }


def _audit_contract_grounding_and_mutation(
    dataset_name: str,
    X_test: np.ndarray,
    feature_names: List[str],
    explainer: Any,
    vector_db: Any,
    extractor: DeltaExtractor,
    n_samples: int = 100,
    n_llm_samples: int = 10,
    llm_model: str = "ollama_chat/qwen2.5:3b",
) -> Dict[str, Any]:
    """
    Valida o contrato Pydantic em todas as n_samples e executa chamadas reais
    ao LLMAdapter (normal + mutação adversarial) em n_llm_samples por dataset,
    exibindo o progresso em tempo real via tqdm e capturando eventuais falhas
    do servidor local sem interromper o benchmark.
    """
    is_local = llm_model.startswith(("ollama/", "ollama_chat/", "openai/"))
    api_key = os.getenv("GEMINI_API_KEY") if not is_local else None
    if n_llm_samples > 0 and not is_local and not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY não encontrada no ambiente. Exporte a chave antes de rodar os testes com LLM."
        )

    llm = LLMAdapter(model_name=llm_model, api_key=api_key, max_retries=2) if n_llm_samples > 0 else None

    domain_dossiers = {
        "heloc": "Domínio de Risco de Crédito (HELOC/FICO): avalie histórico de pagamentos, utilização de crédito rotativo e consultas recentes.",
        "heart": "Domínio Clínico Cardiovascular: avalie biomarcadores cardíacos, pressão arterial, colesterol e resultados eletrocardiográficos.",
        "adult": "Domínio Socioeconômico e Censitário: avalie escolaridade, ocupação, horas trabalhadas e ganhos de capital.",
        "german": "Domínio de Solvência Bancária: avalie duração do empréstimo, montante solicitado, histórico de crédito e liquidez.",
    }
    dossier = domain_dossiers.get(dataset_name)

    n_eval = min(n_samples, len(X_test))
    n_llm = min(n_llm_samples, n_eval)

    contract_schema_pass = 0
    llm_standard_pass = 0
    llm_mutation_pass = 0
    llm_bar = None

    for i in tqdm(range(n_eval), desc=f"  [{dataset_name.upper()}] Contratos Pydantic", unit="amostra", leave=False):
        x_q = X_test[i].reshape(1, -1)
        pred_cls, feat_dict, s_vec = explainer.predict_and_explain(x_q, feature_names)
        neighbors_meta, distances = vector_db.search_neighbors(s_vec, k=12)

        contract = extractor.extract_deltas(
            instance_id=f"{dataset_name}_audit_{i}",
            predicted_class=str(pred_cls),
            instance_features=feat_dict,
            instance_shap=s_vec,
            neighbors_metadata=neighbors_meta,
            distances=distances,
        )

        serialized = contract.model_dump_json()
        reloaded = AnalyticsContract.model_validate_json(serialized)
        if reloaded == contract:
            contract_schema_pass += 1

        if llm is not None and i < n_llm:
            if llm_bar is None:
                llm_bar = tqdm(
                    total=n_llm * 2,
                    desc=f"  [{dataset_name.upper()}] Chamadas LLM ({llm_model.split('/')[-1]})",
                    unit="chamada",
                    leave=True,
                )

            # 2a. Geração padrão (Grounding factual)
            try:
                std_text = llm.generate_explanation(
                    analytics_data=contract,
                    domain_dossier=dossier,
                    strict_grounding=True,
                )
                req_std = LLMAdapter._extract_contract_numbers(contract)
                if not LLMAdapter._find_missing_numbers(std_text, req_std):
                    llm_standard_pass += 1
            except RuntimeError:
                pass

            llm_bar.update(1)
            llm_bar.set_postfix(
                std=f"{llm_standard_pass}/{i+1}",
                adv=f"{llm_mutation_pass}/{i}",
            )

            # 2b. Mutação adversarial: injeta valor extremo anômalo no contrato
            mutated = contract.model_copy(deep=True)
            target_list = mutated.convergent_features or mutated.divergent_features
            if target_list:
                target_list[0].instance_value = -99999.99
                try:
                    adv_text = llm.generate_explanation(
                        analytics_data=mutated,
                        domain_dossier=dossier,
                        strict_grounding=True,
                    )
                    req_adv = LLMAdapter._extract_contract_numbers(mutated)
                    missing_adv = LLMAdapter._find_missing_numbers(adv_text, req_adv)
                    if "-99999.99" in req_adv and not missing_adv:
                        llm_mutation_pass += 1
                except RuntimeError:
                    pass

            llm_bar.update(1)
            llm_bar.set_postfix(
                std=f"{llm_standard_pass}/{i+1}",
                adv=f"{llm_mutation_pass}/{i+1}",
            )

            if i == n_llm - 1 and llm_bar is not None:
                llm_bar.close()

            if not is_local:
                time.sleep(0.5)

    return {
        "audited_samples": n_eval,
        "llm_audited_samples": n_llm,
        "schema_determinism": round(contract_schema_pass / max(n_eval, 1), 4),
        "standard_contract_fidelity": round(llm_standard_pass / max(n_llm, 1), 4),
        "adversarial_mutation_preservation": round(llm_mutation_pass / max(n_llm, 1), 4),
    }

def _generate_paper1_figures(
    bundles: Dict[str, Any],
    models_data: Dict[str, Any],
    fig_dir: str,
) -> None:
    apply_paper_style()

    # 1. Figura PCA 2D do Espaço Latente S_conf (4 benchmarks)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, name in zip(axes.flat, BENCHMARKS_PAPER1):
        bundle = bundles[name]
        _, explainer, _, _ = models_data[name]
        X_sub = bundle.X_val[:250]
        y_sub = bundle.y_val[:250]

        shap_mat = np.array(
            [
                explainer.predict_and_explain(x.reshape(1, -1), bundle.feature_names)[2]
                for x in X_sub
            ]
        )
        pca = PCA(n_components=2, random_state=42)
        proj = pca.fit_transform(shap_mat)
        var_exp = np.sum(pca.explained_variance_ratio_) * 100

        ax.scatter(proj[y_sub == 0, 0], proj[y_sub == 0, 1], c="#d95f02", alpha=0.55, s=18, label="Class 0")
        ax.scatter(proj[y_sub == 1, 0], proj[y_sub == 1, 1], c="#1b9e77", alpha=0.55, s=18, label="Class 1")
        ax.set_title(f"{name.upper()} (PCA Var: {var_exp:.1f}%)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best")

    fig.tight_layout()
    save_figure(fig, fig_dir, "fig1_latent_space_pca")

    # 2. Figura de Ablação de Vizinhança N in [1, 15] no HELOC
    heloc_bundle = bundles["heloc"]
    _, heloc_exp, heloc_db, _ = models_data["heloc"]
    n_values = [1, 2, 3, 5, 8, 10, 12, 15]
    mean_variances = []

    for n_cf in n_values:
        vars_n = []
        for i in range(min(40, len(heloc_bundle.X_test))):
            x_q = heloc_bundle.X_test[i].reshape(1, -1)
            pred_cls, _, s_vec = heloc_exp.predict_and_explain(x_q, heloc_bundle.feature_names)
            neighbors_meta, _ = heloc_db.search_neighbors(s_vec, k=20)
            cfs = [
                n
                for n in neighbors_meta
                if n.get("is_correct", True) and str(n.get("label")) != str(pred_cls)
            ][:n_cf]
            if len(cfs) > 1:
                mat = np.array(
                    [[float(c["features"][fn]) for fn in heloc_bundle.feature_names] for c in cfs]
                )
                vars_n.append(float(np.mean(np.var(mat, axis=0))))
            else:
                vars_n.append(0.0)
        mean_variances.append(float(np.mean(vars_n)))

    fig_ab, ax_ab = plt.subplots(figsize=(6.5, 4.0))
    ax_ab.plot(n_values, mean_variances, marker="o", color="#2b5c8f", linewidth=2)
    ax_ab.axvline(5, color="#d95f02", linestyle="--", linewidth=1.5, label="Operational Baseline (N=5)")
    ax_ab.set_title("Counterfactual Intra-Cluster Variance vs. Neighborhood Size (N)")
    ax_ab.set_xlabel("Counterfactual Neighborhood Size (N)")
    ax_ab.set_ylabel("Mean Feature Variance ($\\sigma^2$)")
    ax_ab.legend()
    fig_ab.tight_layout()
    save_figure(fig_ab, fig_dir, "fig4_ablation_neighbors")


def main() -> None:
    os.makedirs(f"{OUTPUT_DIR}/raw_metrics", exist_ok=True)
    summary_results: Dict[str, Any] = {}
    bundles, models_data = {}, {}

    for name in BENCHMARKS_PAPER1:
        print(f"[Paper 1] Executando protocolo completo para {name.upper()}...")
        bundle = load_benchmark(name)
        model, explainer, vector_db, model_metrics = train_and_calibrate_claris(bundle)
        extractor = DeltaExtractor(bundle.semantic_dict)

        bundles[name] = bundle
        models_data[name] = (model, explainer, vector_db, model_metrics)

        latency = _measure_latency(
            bundle.X_test, bundle.feature_names, explainer, vector_db, extractor, n_runs=100
        )
        recourse = _evaluate_counterfactual_quality(
            model, bundle.X_val, bundle.X_test, bundle.feature_names, explainer, vector_db, n_samples=100
        )
        purity = _evaluate_shap_vs_raw_purity(
            bundle.X_val, bundle.y_val, bundle.X_test, bundle.y_test,
            bundle.feature_names, explainer, vector_db, k=8, n_samples=100
        )
        grounding = _audit_contract_grounding_and_mutation(
         dataset_name=name,
         X_test=bundle.X_test,
         feature_names=bundle.feature_names,
         explainer=explainer,
         vector_db=vector_db,
         extractor=extractor,
         n_samples=100,
         n_llm_samples=10,
         llm_model="ollama_chat/qwen2.5:3b",
        )

        summary_results[name] = {
            "n_features": len(bundle.feature_names),
            "model_metrics": model_metrics,
            "latency": latency,
            "counterfactual_quality": recourse,
            "latent_vs_raw_purity": purity,
            "grounding_audit": grounding,
        }

    with open(f"{OUTPUT_DIR}/raw_metrics/paper1_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2, ensure_ascii=False)

    _generate_paper1_figures(bundles, models_data, f"{OUTPUT_DIR}/figures")
    print(f"✓ Artefatos brutos e figuras do Paper 1 salvos em {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()