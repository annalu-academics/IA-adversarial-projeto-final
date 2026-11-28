from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_medical_insurance(
    csv_path: str = "data/insurance.csv",
    test_size: float = 0.2,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carrega, pré-processa e divide o Medical Insurance Cost Dataset."""
    df = pd.read_csv(csv_path)

    # 1. Pré-processamento de variáveis categóricas (Label Encoding / One-Hot)
    df["sex"] = LabelEncoder().fit_transform(df["sex"])         # male/female -> 0/1
    df["smoker"] = LabelEncoder().fit_transform(df["smoker"])   # yes/no -> 1/0
    
    # One-hot encoding para a região geográfica
    df = pd.get_dummies(df, columns=["region"], drop_first=True)

    # 2. Separação de Features (X) e Alvo (y - charges)
    X = df.drop(columns=["charges"]).astype(float).values
    y = df["charges"].values

    # 3. Divisão treino/validação padrão do pipeline
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    # 4. Normalização das features (crucial para KRR, VQC e MLP)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train, y_train, X_val, y_val
