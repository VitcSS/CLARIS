import os
import json
from typing import Dict, Any

OUTPUT_DIR = "artifacts/paper2_mlops_error_zones"
RAW_JSON_PATH = f"{OUTPUT_DIR}/raw_metrics/paper2_results.json"
TABLES_DIR = f"{OUTPUT_DIR}/tables"

DATASET_LABELS = {
    "heloc": "HELOC",
    "adult": "Adult Census",
    "electricity": "Electricity",
    "bank_marketing": "Bank Marketing",
    "covertype": "Covertype",
}


def _export_table1_error_detection(benchmarks: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Low-Performance Zone Detection (AUROC $\uparrow$) and Residual Error at 80\% Coverage ($\downarrow$)}",
        r"\label{tab:paper2_error_detection}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{CLARIS ($\mathcal{S}_{\text{conf}}$)}} & \multicolumn{2}{c}{\textbf{Raw Space $k$-NN}} & \multicolumn{2}{c}{\textbf{Max Softmax}} & \multicolumn{2}{c}{\textbf{Pred. Entropy}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
        r"\textbf{Dataset} & \textbf{AUROC} & \textbf{Risk@80\%} & \textbf{AUROC} & \textbf{Risk@80\%} & \textbf{AUROC} & \textbf{Risk@80\%} & \textbf{AUROC} & \textbf{Risk@80\%} \\",
        r"\midrule",
    ]

    for key, label in DATASET_LABELS.items():
        if key not in benchmarks:
            continue
        ez = benchmarks[key]["error_zone_detection"]
        c = ez["CLARIS_Latent_Sconf"]
        r = ez["Raw_Space_KNN"]
        s = ez["Max_Softmax_Uncertainty"]
        e = ez["Predictive_Entropy"]
        lines.append(
            f"{label} & \\textbf{{{c['error_auroc']:.4f}}} & \\textbf{{{c['risk_at_80_coverage']*100:.2f}\\%}} & "
            f"{r['error_auroc']:.4f} & {r['risk_at_80_coverage']*100:.2f}\\% & "
            f"{s['error_auroc']:.4f} & {s['risk_at_80_coverage']*100:.2f}\\% & "
            f"{e['error_auroc']:.4f} & {e['risk_at_80_coverage']*100:.2f}\\% \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    return "\n".join(lines)


def _export_table2_ablation_srisk(benchmarks: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study of Topological Risk Score ($S_{\text{risk}}$) Components (AUROC)}",
        r"\label{tab:paper2_ablation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{$E_{k,w}$ Only} & \textbf{$E_{k,w} + H(y)$} & \textbf{Full $S_{\text{risk}}$ ($+\tilde{d}_E$)} \\",
        r"\midrule",
    ]

    for key, label in DATASET_LABELS.items():
        if key not in benchmarks:
            continue
        ez = benchmarks[key]["error_zone_detection"]
        a1 = ez["Ablation_WeightedErr_Only"]["error_auroc"]
        a2 = ez["Ablation_Err_Plus_Entropy"]["error_auroc"]
        a3 = ez["CLARIS_Latent_Sconf"]["error_auroc"]
        lines.append(f"{label} & {a1:.4f} & {a2:.4f} & \\textbf{{{a3:.4f}}} \\\\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines)


def _export_table3_concept_drift_vs_baselines(benchmarks: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pure Concept Drift ($P(Y \mid X)$ Inversion with Stationary $P(X)$): Raw Shift Baselines vs. CLARIS Cosine Drop}",
        r"\label{tab:paper2_concept_drift}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Raw KS} & \textbf{Raw MMD$^2$} & \textbf{Cosine Before $\to$ After} & \textbf{$\Delta \overline{\cos\theta}$ Drop} \\",
        r"\midrule",
    ]

    for key, label in DATASET_LABELS.items():
        if key not in benchmarks:
            continue
        probe = benchmarks[key]["drift_analysis"]["pure_concept_drift_probe"]
        lines.append(
            f"{label} & {probe['raw_ks_shift']:.4f} & {probe['raw_mmd_shift']:.4f} & "
            f"{probe['cosine_before']:.3f} $\\to$ {probe['cosine_after']:.3f} & "
            f"\\textbf{{-{probe['cosine_drop']:.4f}}} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines)


def _export_table4_confusion_matrix(rc: Dict[str, Any]) -> str:
    cm = rc["confusion_matrix"]
    acc = rc["diagnostic_accuracy"] * 100.0
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Unified Root-Cause Diagnostic Confusion Matrix (Global P90 Calibration, Accuracy = {acc:.2f}\\%)}}",
        r"\label{tab:paper2_root_cause}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Injected Pathology $\backslash$ Diagnosed} & \textbf{Data Sparsity} & \textbf{Subgroup Bias} & \textbf{Label Overlap} \\",
        r"\midrule",
        f"\\textbf{{Data Sparsity}} & \\textbf{{{cm[0][0]}}} & {cm[0][1]} & {cm[0][2]} \\\\",
        f"\\textbf{{Subgroup Bias}} & {cm[1][0]} & \\textbf{{{cm[1][1]}}} & {cm[1][2]} \\\\",
        f"\\textbf{{Label Overlap Noise}} & {cm[2][0]} & {cm[2][1]} & \\textbf{{{cm[2][2]}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    if not os.path.exists(RAW_JSON_PATH):
        raise FileNotFoundError(f"Arquivo não encontrado: {RAW_JSON_PATH}")

    with open(RAW_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs(TABLES_DIR, exist_ok=True)
    outputs = {
        "table1_error_detection.tex": _export_table1_error_detection(data["benchmarks"]),
        "table2_srisk_ablation.tex": _export_table2_ablation_srisk(data["benchmarks"]),
        "table3_concept_drift_baselines.tex": _export_table3_concept_drift_vs_baselines(data["benchmarks"]),
        "table4_root_cause_matrix.tex": _export_table4_confusion_matrix(data["root_cause_diagnosis"]),
    }

    for filename, tex in outputs.items():
        with open(os.path.join(TABLES_DIR, filename), "w", encoding="utf-8") as f:
            f.write(tex + "\n")

    print(f"✓ Tabelas LaTeX do Paper 2 exportadas com sucesso em {TABLES_DIR}/")


if __name__ == "__main__":
    main()