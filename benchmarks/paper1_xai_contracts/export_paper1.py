# benchmarks/paper1_xai_contracts/export_paper1.py
import os
import json
from typing import Dict, Any

OUTPUT_DIR = "artifacts/paper1_xai_contracts"
RAW_JSON_PATH = f"{OUTPUT_DIR}/raw_metrics/paper1_results.json"
TABLES_DIR = f"{OUTPUT_DIR}/tables"

DATASET_DISPLAY_NAMES = {
    "heloc": "HELOC",
    "heart": "Heart Disease",
    "adult": "Adult Census",
    "german": "German Credit",
}


def _export_table1_latency(data: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Local Deterministic Pipeline Latency Decomposition (ms) Across Benchmarks}",
        r"\label{tab:paper1_latency}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{TreeSHAP (ms)} & \textbf{HNSW Search (ms)} & \textbf{DeltaExtractor (ms)} & \textbf{Total Local (ms)} \\",
        r"\midrule",
    ]

    for key, label in DATASET_DISPLAY_NAMES.items():
        if key not in data:
            continue
        lat = data[key]["latency"]
        shap_str = f"{lat['shap_mean_ms']:.3f} $\\pm$ {lat['shap_std_ms']:.3f}"
        hnsw_str = f"{lat['hnsw_mean_ms']:.3f} $\\pm$ {lat['hnsw_std_ms']:.3f}"
        ext_str = f"{lat['extractor_mean_ms']:.3f} $\\pm$ {lat['extractor_std_ms']:.3f}"
        tot_str = f"\\textbf{{{lat['total_mean_ms']:.3f}}}"
        lines.append(f"{label} & {shap_str} & {hnsw_str} & {ext_str} & {tot_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def _export_table2_grounding(data: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Contract Determinism ($N=100$) and Real LLM Grounding \& Adversarial Audit ($N_{\text{LLM}}$)}",
        r"\label{tab:paper1_grounding}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Schema ($N$)} & \textbf{Schema Det.} & \textbf{LLM ($N_{\text{LLM}}$)} & \textbf{Std. Fidelity} & \textbf{Adv. Preservation} \\",
        r"\midrule",
    ]

    for key, label in DATASET_DISPLAY_NAMES.items():
        if key not in data:
            continue
        ga = data[key]["grounding_audit"]
        n_schema = ga.get("audited_samples", 100)
        schema_det = ga.get("schema_determinism", ga.get("standard_contract_fidelity", 1.0)) * 100.0
        n_llm = ga.get("llm_audited_samples", n_schema)
        std_fid = ga["standard_contract_fidelity"] * 100.0
        adv_pres = ga["adversarial_mutation_preservation"] * 100.0

        lines.append(
            f"{label} & {n_schema} & {schema_det:.1f}\\% & {n_llm} & {std_fid:.1f}\\% & {adv_pres:.1f}\\% \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def _export_table3_counterfactuals(data: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Counterfactual Recourse Quality: Classic CBR ($N=1$) vs. CLARIS Margin-Weighted Centroid ($N=5$)}",
        r"\label{tab:paper1_counterfactuals}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Classic CBR ($N=1$)}} & \multicolumn{3}{c}{\textbf{CLARIS Centroid ($N=5$)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Dataset} & \textbf{Validity} & \textbf{Prox. ($L_2$)} & \textbf{Plaus.} & \textbf{Validity} & \textbf{Prox. ($L_2$)} & \textbf{Plaus.} \\",
        r"\midrule",
    ]

    for key, label in DATASET_DISPLAY_NAMES.items():
        if key not in data:
            continue
        cf = data[key]["counterfactual_quality"]
        c1 = cf["Classic_CBR_N1"]
        c5 = cf["CLARIS_Centroid_N5"]

        lines.append(
            f"{label} & {c1['validity']*100:.1f}\\% & {c1['proximity_l2']:.3f} & {c1['plausibility_dist']:.3f} & "
            f"{c5['validity']*100:.1f}\\% & {c5['proximity_l2']:.3f} & {c5['plausibility_dist']:.3f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def _export_table4_purity(data: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Neighborhood Label Purity ($k=8$): Latent SHAP Space ($\mathcal{S}_{\text{conf}}$) vs. Raw Feature Space ($X$)}",
        r"\label{tab:paper1_purity}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Raw Space Purity ($X$)} & \textbf{SHAP Space Purity ($\mathcal{S}_{\text{conf}}$)} & \textbf{Purity Gain} \\",
        r"\midrule",
    ]

    for key, label in DATASET_DISPLAY_NAMES.items():
        if key not in data:
            continue
        pur = data[key]["latent_vs_raw_purity"]
        raw_p = pur["raw_space_purity"] * 100.0
        shap_p = pur["shap_space_purity"] * 100.0
        gain_pp = pur["purity_gain"] * 100.0

        lines.append(
            f"{label} & {raw_p:.2f}\\% & {shap_p:.2f}\\% & \\textbf{{+{gain_pp:.2f} p.p.}} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    if not os.path.exists(RAW_JSON_PATH):
        raise FileNotFoundError(
            f"Arquivo de métricas não encontrado em {RAW_JSON_PATH}. Execute run_paper1.py primeiro."
        )

    with open(RAW_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs(TABLES_DIR, exist_ok=True)

    outputs = {
        "table1_latency.tex": _export_table1_latency(data),
        "table2_grounding_adversarial.tex": _export_table2_grounding(data),
        "table3_counterfactual_quality.tex": _export_table3_counterfactuals(data),
        "table4_latent_vs_raw_purity.tex": _export_table4_purity(data),
    }

    for filename, tex_content in outputs.items():
        out_path = os.path.join(TABLES_DIR, filename)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(tex_content + "\n")

    print(f"✓ Tabelas LaTeX do Paper 1 exportadas com sucesso em {TABLES_DIR}/")


if __name__ == "__main__":
    main()