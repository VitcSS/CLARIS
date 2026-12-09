import os
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import fetch_openml, fetch_covtype

# Dicionários Semânticos Padronizados
SEMANTIC_DICTS: Dict[str, Dict[str, str]] = {
    # --------------------------------------------------------------------------
    # 1. HELOC (FICO Credit Risk) - 23 Features (snake_case HF + CamelCase FICO)
    # --------------------------------------------------------------------------
    "heloc": {
        # Formato snake_case (mstz/heloc / Hugging Face)
        "estimate_of_risk": "Estimativa Consolidada de Risco Externo",
        "months_since_first_trade": "Meses desde a Abertura da Linha Mais Antiga",
        "months_since_last_trade": "Meses desde a Abertura da Linha Mais Recente",
        "months_since_most_recent_trade": "Meses desde a Abertura da Linha Mais Recente",
        "average_duration_of_resolution": "Média de Duração de Resolução de Linhas",
        "average_months_in_file": "Média de Meses de Histórico em Arquivo",
        "number_of_satisfactory_trades": "Número de Linhas de Crédito Satisfatórias",
        "satisfactory_trades_count": "Número de Linhas de Crédito Satisfatórias",
        "nr_trades_insolvent_for_over_60_days": "Linhas Insolventes por Mais de 60 Dias",
        "trades_60_days_late_count": "Linhas com Atraso de 60+ Dias",
        "nr_trades_insolvent_for_over_90_days": "Linhas Insolventes por Mais de 90 Dias",
        "trades_90_days_late_count": "Linhas com Atraso de 90+ Dias",
        "percentage_of_legal_trades": "Percentual de Linhas em Situação Legal",
        "trades_never_late_percentage": "Percentual de Linhas Nunca Inadimplentes",
        "months_since_last_illegal_trade": "Meses desde a Última Operação Irregular",
        "months_since_last_delinquency": "Meses desde a Inadimplência Mais Recente",
        "maximum_illegal_trades_over_last_year": "Máximo de Operações Irregulares no Último Ano",
        "max_delinquency_12m": "Gravidade Máxima de Inadimplência nos Últimos 12 Meses",
        "max_delinquency_ever": "Gravidade Máxima Histórica de Inadimplência",
        "total_trades_count": "Número Total de Linhas de Crédito",
        "nr_total_trades": "Número Total de Linhas de Crédito",
        "trades_opened_12m_count": "Linhas de Crédito Abertas nos Últimos 12 Meses",
        "percentage_of_installment_trades": "Percentual de Linhas com Pagamento Parcelado",
        "installment_trades_percentage": "Percentual de Linhas com Pagamento Parcelado",
        "months_since_last_inquiry_excl_7d": "Meses desde a Consulta Mais Recente (excl. 7 dias)",
        "months_since_last_inquiry_not_recent": "Meses desde a Consulta de Crédito Anterior",
        "nr_inquiries_in_last_6_months": "Consultas de Crédito nos Últimos 6 Meses",
        "inquiries_6m_count": "Consultas de Crédito nos Últimos 6 Meses",
        "nr_inquiries_in_last_6_months_not_recent": "Consultas nos Últimos 6 Meses Não Recentes",
        "inquiries_6m_excl_7d_count": "Consultas nos Últimos 6 Meses Não Recentes",
        "net_fraction_of_revolving_burden": "Taxa de Utilização de Limite Rotativo (%)",
        "revolving_burden_percentage": "Taxa de Utilização de Limite Rotativo (%)",
        "net_fraction_of_installment_burden": "Taxa de Utilização de Financiamento Parcelado (%)",
        "installment_burden_percentage": "Taxa de Utilização de Financiamento Parcelado (%)",
        "nr_revolving_trades_with_balance": "Linhas Rotativas com Saldo Devedor",
        "revolving_trades_with_balance_count": "Linhas Rotativas com Saldo Devedor",
        "nr_installment_trades_with_balance": "Linhas Parceladas com Saldo Devedor",
        "installment_trades_with_balance_count": "Linhas Parceladas com Saldo Devedor",
        "nr_banks_with_high_ratio": "Bancos com Alta Taxa de Utilização de Limite",
        "bank_trades_high_utilization_count": "Bancos com Alta Taxa de Utilização de Limite",
        "percentage_trades_with_balance": "Percentual de Linhas com Saldo Devedor",
        "trades_with_balance_percentage": "Percentual de Linhas com Saldo Devedor",
        # Formato CamelCase (FICO / OpenML)
        "ExternalRiskEstimate": "Estimativa Consolidada de Risco Externo",
        "MSinceOldestTradeOpen": "Meses desde a Abertura da Linha Mais Antiga",
        "MSinceMostRecentTradeOpen": "Meses desde a Abertura da Linha Mais Recente",
        "AverageMInFile": "Média de Meses de Histórico em Arquivo",
        "NumSatisfactoryTrades": "Número de Linhas de Crédito Satisfatórias",
        "NumTrades60Ever2DerogPubRec": "Linhas Insolventes por Mais de 60 Dias",
        "NumTrades90Ever2DerogPubRec": "Linhas Insolventes por Mais de 90 Dias",
        "PercentTradesNeverDelinquent": "Percentual de Linhas Nunca Inadimplentes",
        "MSinceMostRecentDelinquency": "Meses desde a Inadimplência Mais Recente",
        "MaxDelq2PublicRecLast12M": "Gravidade Máxima de Inadimplência nos Últimos 12 Meses",
        "MaxDelqEver": "Gravidade Máxima Histórica de Inadimplência",
        "NumTotalTrades": "Número Total de Linhas de Crédito",
        "NumTradesOpeninLast12M": "Linhas de Crédito Abertas nos Últimos 12 Meses",
        "PercentInstallTrades": "Percentual de Linhas com Pagamento Parcelado",
        "MSinceMostRecentInqexcl7days": "Meses desde a Consulta Mais Recente (excl. 7 dias)",
        "NumInqLast6M": "Consultas de Crédito nos Últimos 6 Meses",
        "NumInqLast6Mexcl7days": "Consultas nos Últimos 6 Meses Não Recentes",
        "NetFractionRevolvingBurden": "Taxa de Utilização de Limite Rotativo (%)",
        "NetFractionInstallBurden": "Taxa de Utilização de Financiamento Parcelado (%)",
        "NumRevolvingTradesWBalance": "Linhas Rotativas com Saldo Devedor",
        "NumInstallTradesWBalance": "Linhas Parceladas com Saldo Devedor",
        "NumBank2NatlTradesWHighUtilization": "Bancos com Alta Taxa de Utilização de Limite",
        "PercentTradesWBalance": "Percentual de Linhas com Saldo Devedor",
    },

    # --------------------------------------------------------------------------
    # 2. Heart Disease (UCI / Clinical Risk) - 13 Biomarcadores
    # --------------------------------------------------------------------------
    "heart": {
        "age": "Idade do Paciente (anos)",
        "sex": "Sexo Biológico (1=Masc, 0=Fem)",
        "cp": "Tipo de Dor Torácica (Escala Anginosa 1 a 4)",
        "chest_pain_type": "Tipo de Dor Torácica (Escala Anginosa 1 a 4)",
        "trestbps": "Pressão Arterial Sistólica em Repouso (mmHg)",
        "resting_blood_pressure": "Pressão Arterial Sistólica em Repouso (mmHg)",
        "chol": "Colesterol Sérico Total (mg/dl)",
        "cholesterol": "Colesterol Sérico Total (mg/dl)",
        "fbs": "Glicemia de Jejum > 120 mg/dl (1=Sim, 0=Não)",
        "fasting_blood_sugar": "Glicemia de Jejum > 120 mg/dl (1=Sim, 0=Não)",
        "restecg": "Resultados do Eletrocardiograma em Repouso",
        "resting_electrocardiographic_results": "Resultados do Eletrocardiograma em Repouso",
        "thalach": "Frequência Cardíaca Máxima Atingida (bpm)",
        "maximum_heart_rate_achieved": "Frequência Cardíaca Máxima Atingida (bpm)",
        "exang": "Angina Induzida por Exercício Físico (1=Sim, 0=Não)",
        "exercise_induced_angina": "Angina Induzida por Exercício Físico (1=Sim, 0=Não)",
        "oldpeak": "Depressão do Segmento ST Induzida por Exercício (mm)",
        "st_depression": "Depressão do Segmento ST Induzida por Exercício (mm)",
        "slope": "Inclinação do Segmento ST no Esforço Máximo",
        "slope_of_the_peak_exercise_st_segment": "Inclinação do Segmento ST no Esforço Máximo",
        "ca": "Número de Vasos Maiores Fluoroscopia (0 a 3)",
        "number_of_major_vessels_colored_by_flourosopy": "Número de Vasos Maiores Fluoroscopia (0 a 3)",
        "thal": "Cintilografia de Perfusão Miocárdica / Talassemia",
        "thalassemia": "Cintilografia de Perfusão Miocárdica / Talassemia",
    },

    # --------------------------------------------------------------------------
    # 3. Adult Census Income - 14 Atributos Sociodemográficos
    # --------------------------------------------------------------------------
    "adult": {
        "age": "Idade do Indivíduo (anos)",
        "workclass": "Regime e Setor de Trabalho",
        "fnlwgt": "Peso Amostral Ponderado no Censo",
        "final_weight": "Peso Amostral Ponderado no Censo",
        "education": "Grau de Escolaridade Formulado",
        "education-num": "Nível de Escolaridade em Anos Cumpridos",
        "education_num": "Nível de Escolaridade em Anos Cumpridos",
        "marital-status": "Estado Civil",
        "marital_status": "Estado Civil",
        "occupation": "Ocupação Profissional",
        "relationship": "Papel de Relacionamento Familiar",
        "race": "Cor / Raça Declarada",
        "sex": "Sexo Biológico (Atributo Protegido)",
        "is_male": "Sexo Biológico Masculino (Atributo Protegido)",
        "capital-gain": "Ganhos de Capital Financeiro ($)",
        "capital_gain": "Ganhos de Capital Financeiro ($)",
        "capital-loss": "Perdas de Capital Financeiro ($)",
        "capital_loss": "Perdas de Capital Financeiro ($)",
        "hours-per-week": "Jornada Semanal de Trabalho (horas)",
        "hours_per_week": "Jornada Semanal de Trabalho (horas)",
        "hours_worked_per_week": "Jornada Semanal de Trabalho (horas)",
        "native-country": "País de Origem",
        "native_country": "País de Origem",
    },

    # --------------------------------------------------------------------------
    # 4. German Credit (Statlog / mstz/german) - 20 Atributos Bancários
    # --------------------------------------------------------------------------
    "german": {
        # Colunas mstz/german
        "checking_account_status": "Saldo da Conta Corrente Bancária",
        "account_life_in_months": "Prazo do Financiamento (meses)",
        "credit_status": "Histórico Prévio de Pagamento de Crédito",
        "loan_purpose": "Finalidade do Empréstimo Solicitado",
        "current_credit": "Montante Total do Crédito ($)",
        "current_savings": "Saldo em Poupança e Aplicações",
        "employed_since": "Tempo de Permanência no Emprego Atual",
        "installment_rate_percentage": "Comprometimento da Renda Mensal com Parcelas (%)",
        "is_male": "Sexo Biológico Masculino (Atributo Protegido)",
        "marital_status": "Estado Civil do Tomador",
        "guarantors": "Presença de Co-devedores ou Fiadores",
        "years_living_in_current_residence": "Tempo de Permanência na Residência Atual (anos)",
        "age": "Idade do Solicitante (anos)",
        "installment_plans": "Outros Planos e Parcelamentos em Aberto",
        "housing_status": "Tipo de Moradia (Própria, Alugada ou Cedida)",
        "nr_credit_accounts_in_bank": "Número de Créditos Ativos Nesta Instituição",
        "job_status": "Qualificação e Nível do Emprego",
        "number_of_people_in_support": "Número de Dependentes Econômicos Diretos",
        "has_registered_phone_number": "Posse de Linha Telefônica Cadastrada",
        "is_foreign": "Condição de Trabalhador Estrangeiro",
        # Colunas OpenML (data_id=31) / UCI
        "checking_status": "Saldo da Conta Corrente Bancária",
        "duration": "Prazo do Financiamento (meses)",
        "credit_history": "Histórico Prévio de Pagamento de Crédito",
        "purpose": "Finalidade do Empréstimo Solicitado",
        "credit_amount": "Montante Total do Crédito ($)",
        "savings_status": "Saldo em Poupança e Aplicações",
        "employment": "Tempo de Permanência no Emprego Atual",
        "installment_commitment": "Comprometimento da Renda Mensal com Parcelas (%)",
        "personal_status": "Estado Civil e Sexo do Tomador",
        "other_parties": "Presença de Co-devedores ou Fiadores",
        "residence_since": "Tempo de Permanência na Residência Atual (anos)",
        "property_magnitude": "Patrimônio Imobiliário e Bens Vinculados",
        "other_payment_plans": "Outros Planos e Parcelamentos em Aberto",
        "housing": "Tipo de Moradia (Própria, Alugada ou Cedida)",
        "existing_credits": "Número de Créditos Ativos Nesta Instituição",
        "job": "Qualificação e Nível do Emprego",
        "num_dependents": "Número de Dependentes Econômicos Diretos",
        "own_telephone": "Posse de Linha Telefônica Cadastrada",
        "foreign_worker": "Condição de Trabalhador Estrangeiro",
    },

    # --------------------------------------------------------------------------
    # 5. Electricity (Elec2 - OpenML 151) - 8 Features de Mercado Elétrico
    # --------------------------------------------------------------------------
    "electricity": {
        "date": "Data Normalizada do Registro",
        "day": "Dia da Semana (1 a 7)",
        "period": "Período do Dia (Intervalos de 30 min)",
        "nswprice": "Preço da Energia em New South Wales ($/MWh)",
        "nswdemand": "Demanda de Energia em New South Wales (MW)",
        "vicprice": "Preço da Energia em Victoria ($/MWh)",
        "vicdemand": "Demanda de Energia em Victoria (MW)",
        "transfer": "Transferência Programada de Energia entre Estados",
    },

    # --------------------------------------------------------------------------
    # 6. Bank Marketing (UCI / OpenML 1461) - 16 Features Bancárias
    # --------------------------------------------------------------------------
    "bank_marketing": {
        "V1": "Idade do Cliente (anos)",
        "age": "Idade do Cliente (anos)",
        "V2": "Categoria de Ocupação Profissional",
        "job": "Categoria de Ocupação Profissional",
        "V3": "Estado Civil",
        "marital": "Estado Civil",
        "V4": "Nível de Escolaridade",
        "education": "Nível de Escolaridade",
        "V5": "Possui Crédito em Inadimplência",
        "default": "Possui Crédito em Inadimplência",
        "V6": "Saldo Médio Anual em Conta (Euros)",
        "balance": "Saldo Médio Anual em Conta (Euros)",
        "V7": "Possui Financiamento Imobiliário",
        "housing": "Possui Financiamento Imobiliário",
        "V8": "Possui Empréstimo Pessoal",
        "loan": "Possui Empréstimo Pessoal",
        "V9": "Canal de Contato da Campanha",
        "contact": "Canal de Contato da Campanha",
        "V10": "Dia do Mês do Último Contato",
        "day": "Dia do Mês do Último Contato",
        "V11": "Mês do Último Contato",
        "month": "Mês do Último Contato",
        "V12": "Duração do Último Contato (segundos)",
        "duration": "Duração do Último Contato (segundos)",
        "V13": "Número de Contatos nesta Campanha",
        "campaign": "Número de Contatos nesta Campanha",
        "V14": "Dias desde o Contato em Campanha Anterior",
        "pdays": "Dias desde o Contato em Campanha Anterior",
        "V15": "Número de Contatos em Campanhas Anteriores",
        "previous": "Número de Contatos em Campanhas Anteriores",
        "V16": "Desfecho da Campanha de Marketing Anterior",
        "poutcome": "Desfecho da Campanha de Marketing Anterior",
    },

    # --------------------------------------------------------------------------
    # 7. Covertype (Forest Cover - Sklearn) - Variáveis Ambientais e Topográficas
    # --------------------------------------------------------------------------
    "covertype": {
        "Elevation": "Elevação do Terreno (metros)",
        "Aspect": "Azimute / Orientação da Encosta (graus)",
        "Slope": "Declividade do Terreno (graus)",
        "Horizontal_Distance_To_Hydrology": "Distância Horizontal até Recurso Hídrico (m)",
        "Vertical_Distance_To_Hydrology": "Distância Vertical até Recurso Hídrico (m)",
        "Horizontal_Distance_To_Roadways": "Distância Horizontal até Rodovias (m)",
        "Hillshade_9am": "Índice de Sombreamento às 09h (0-255)",
        "Hillshade_Noon": "Índice de Sombreamento ao Meio-Dia (0-255)",
        "Hillshade_3pm": "Índice de Sombreamento às 15h (0-255)",
        "Horizontal_Distance_To_Fire_Points": "Distância Horizontal até Focos Históricos de Incêndio (m)",
        "Wilderness_Area_0": "Área Silvestre: Rawah",
        "Wilderness_Area_1": "Área Silvestre: Neota",
        "Wilderness_Area_2": "Área Silvestre: Comanche Peak",
        "Wilderness_Area_3": "Área Silvestre: Cache la Poudre",
        **{f"Soil_Type_{i}": f"Classificação Geológica do Solo (Tipo {i + 1})" for i in range(40)},
    },
}

def _fetch_raw_dataframe(name: str) -> Tuple[pd.DataFrame, str]:
    """
    Carrega o DataFrame bruto e identifica a coluna alvo usando cascata resiliente:
      1. Hugging Face `datasets` (Parquet/Arrow estável)
      2. OpenML (`fetch_openml`)
      3. Espelhos CSV diretos
    """
    if name == "heloc":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("mstz/heloc", split="train").to_pandas()
        except Exception:
            try:
                df = fetch_openml(data_id=45026, as_frame=True, parser="auto").frame
            except Exception:
                df = pd.read_csv(
                    "https://raw.githubusercontent.com/jphall663/interpretable_machine_learning_with_python/master/data/heloc_dataset_v1.csv"
                )
        df.columns = df.columns.str.strip()
        for c in ["is_at_risk", "is_risk_performance_good", "RiskPerformance", "risk_performance", "target"]:
            if c in df.columns:
                return df, c
        return df, df.columns[0]

    elif name == "heart":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("imodels/heart-disease", split="train").to_pandas()
        except Exception:
            try:
                df = fetch_openml(data_id=43682, as_frame=True, parser="auto").frame
            except Exception:
                df = pd.read_csv(
                    "https://raw.githubusercontent.com/Open-Source-AI-Medical-Technologies/Heart-Disease-UCI-Dataset/master/heart.csv"
                )
        df.columns = df.columns.str.strip()
        for c in ["target", "condition", "heart_disease", "is_heart_disease_present", "num"]:
            if c in df.columns:
                return df, c
        return df, df.columns[-1]

    elif name == "adult":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("mstz/adult", split="train").to_pandas()
        except Exception:
            try:
                from datasets import load_dataset
                df = load_dataset("scikit-learn/adult-census-income", split="train").to_pandas()
            except Exception:
                df = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/adult.csv")
        df.columns = df.columns.str.strip()
        for c in ["over_threshold", "income", "class", "target", "over_50k"]:
            if c in df.columns:
                return df, c
        return df, df.columns[-1]

    elif name == "german":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("imodels/credit-g", split="train").to_pandas()
        except Exception:
            df = fetch_openml(data_id=31, as_frame=True, parser="auto").frame
        df.columns = df.columns.str.strip()
        for c in ["class", "target", "credit_risk"]:
            if c in df.columns:
                return df, c
        return df, df.columns[-1]

    elif name == "electricity":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("mstz/electricity", split="train").to_pandas()
        except Exception:
            try:
                # parser="liac-arff" contorna o bug do parser pandas com categorias inteiras no ARFF
                bunch = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
                df = bunch.frame
            except Exception:
                df = pd.read_csv(
                    "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master/elec.csv"
                )
        df.columns = df.columns.str.strip()
        for c in ["class", "target", "is_up"]:
            if c in df.columns:
                return df, c
        return df, df.columns[-1]

    elif name == "bank_marketing":
        df = None
        try:
            from datasets import load_dataset
            df = load_dataset("mstz/bank", split="train").to_pandas()
        except Exception:
            try:
                bunch = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
                df = bunch.frame
            except Exception:
                df = pd.read_csv(
                    "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv", sep=";"
                )
        df.columns = df.columns.str.strip()
        for c in ["Class", "y", "target", "deposit", "subscribed"]:
            if c in df.columns:
                return df, c
        return df, df.columns[-1]

    elif name == "covertype":
        cov = fetch_covtype(as_frame=True)
        df = cov.data.copy()
        df["target"] = (cov.target == 1).astype(int)
        return df, "target"

    raise ValueError(f"Benchmark desconhecido: {name}")

@dataclass
class DatasetBundle:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    semantic_dict: Dict[str, str]
    subgroups_val: Optional[List[Dict[str, str]]] = None
    subgroups_test: Optional[List[Dict[str, str]]] = None
    temporal_order: bool = False


def _encode_dataframe(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    df_proc = df.copy()
    for col in df_proc.columns:
        if df_proc[col].dtype == "object" or str(df_proc[col].dtype) in ("category", "string", "bool"):
            cleaned = (
                df_proc[col]
                .astype(str)
                .str.strip()
                .replace({"?": "MISSING", "nan": "MISSING", "None": "MISSING", "<NA>": "MISSING", "": "MISSING"})
            )
            le = LabelEncoder()
            df_proc[col] = le.fit_transform(cleaned)
        else:
            s_num = pd.to_numeric(df_proc[col], errors="coerce")
            med = s_num.median()
            df_proc[col] = s_num.fillna(0.0 if pd.isna(med) else med)
    arr = np.nan_to_num(df_proc.values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return arr, list(df_proc.columns)


def _three_way_split(
    X: np.ndarray,
    y: np.ndarray,
    subgroups: Optional[List[Dict[str, str]]] = None,
    temporal_order: bool = False,
    seed: int = 42,
):
    """
    Particiona os dados em 60% D_train / 20% D_val / 20% D_test.
    Se temporal_order=True (ex.: Electricity / Bank Marketing), preserva a ordem cronológica.
    """
    n = len(X)
    if temporal_order:
        i1 = int(n * 0.60)
        i2 = int(n * 0.80)
        sg_val = subgroups[i1:i2] if subgroups else None
        sg_test = subgroups[i2:] if subgroups else None
        return X[:i1], y[:i1], X[i1:i2], y[i1:i2], X[i2:], y[i2:], sg_val, sg_test

    indices = np.arange(n)
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.40, random_state=seed, stratify=y
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    sg_val = [subgroups[i] for i in idx_val] if subgroups else None
    sg_test = [subgroups[i] for i in idx_test] if subgroups else None

    return (
        X[idx_train],
        y_train,
        X[idx_val],
        y_val,
        X[idx_test],
        y_test,
        sg_val,
        sg_test,
    )


def load_benchmark(
    name: str,
    cache_dir: str = "data/processed",
    max_samples: Optional[int] = 15000,
    seed: int = 42,
) -> DatasetBundle:
    """
    Carrega e particiona qualquer benchmark suportado pelo CLARIS:
      - Paper 1: 'heloc', 'heart', 'adult', 'german'
      - Paper 2: 'heloc', 'adult', 'electricity', 'bank_marketing', 'covertype'
    """
    name = name.lower()
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, f"{name}_split.npz")
    meta_path = os.path.join(cache_dir, f"{name}_meta.json")

    if os.path.exists(npz_path) and os.path.exists(meta_path):
        arrays = np.load(npz_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return DatasetBundle(
            name=name,
            X_train=np.nan_to_num(arrays["X_train"], nan=0.0, posinf=0.0, neginf=0.0),
            y_train=arrays["y_train"],
            X_val=np.nan_to_num(arrays["X_val"], nan=0.0, posinf=0.0, neginf=0.0),
            y_val=arrays["y_val"],
            X_test=np.nan_to_num(arrays["X_test"], nan=0.0, posinf=0.0, neginf=0.0),
            y_test=arrays["y_test"],
            feature_names=meta["feature_names"],
            semantic_dict=meta["semantic_dict"],
            subgroups_val=meta.get("subgroups_val"),
            subgroups_test=meta.get("subgroups_test"),
            temporal_order=meta.get("temporal_order", False),
        )


    subgroups: Optional[List[Dict[str, str]]] = None
    temporal_order = False

    raw, target_col = _fetch_raw_dataframe(name)
    temporal_order = name in ("electricity", "bank_marketing")

    # Mapeamento universal do vetor alvo binário (0 e 1)
    y_series = raw[target_col].astype(str).str.strip().str.replace(".", "", regex=False).str.lower()
    positive_tokens = {"good", "1", "10", "true", "yes", "up", ">50k", "2"}
    y = y_series.isin(positive_tokens).astype(int).values

    # Caso especial: no mstz/heloc a coluna 'is_at_risk' marca 1=Bad, 0=Good
    if target_col.lower() == "is_at_risk":
        y = 1 - y

    X_df = raw.drop(columns=[target_col])

    if name == "heloc":
        X_df = X_df.replace([-7, -8, -9], np.nan)
    elif name == "adult":
        sex_col = next((c for c in X_df.columns if c.lower() in ("sex", "is_male")), None)
        race_col = next((c for c in X_df.columns if c.lower() == "race"), None)
        subgroups = [
            {
                "sex": str(row[sex_col]) if sex_col else "UNK",
                "race": str(row[race_col]) if race_col else "UNK",
            }
            for _, row in X_df.iterrows()
        ]
    elif name == "german":
        ps_col = next((c for c in X_df.columns if "personal" in c.lower() or "male" in c.lower()), None)
        if ps_col:
            subgroups = [{ps_col: str(v)} for v in X_df[ps_col]]
    elif name == "covertype" and max_samples and len(X_df) > max_samples:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(X_df), size=max_samples, replace=False)
        X_df = X_df.iloc[sel].reset_index(drop=True)
        y = y[sel]

    X, feature_names = _encode_dataframe(X_df)
    X_train, y_train, X_val, y_val, X_test, y_test, sg_val, sg_test = _three_way_split(
        X, y, subgroups=subgroups, temporal_order=temporal_order, seed=seed
    )

    base_dict = SEMANTIC_DICTS.get(name, {})
    semantic_dict = {fn: base_dict.get(fn, fn.replace("_", " ").title()) for fn in feature_names}

    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_names": feature_names,
                "semantic_dict": semantic_dict,
                "subgroups_val": sg_val,
                "subgroups_test": sg_test,
                "temporal_order": temporal_order,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return DatasetBundle(
        name=name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        semantic_dict=semantic_dict,
        subgroups_val=sg_val,
        subgroups_test=sg_test,
        temporal_order=temporal_order,
    )