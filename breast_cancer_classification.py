
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

def load_data():
    base_path = Path(__file__).parent
    possible_paths = [
        base_path / "data.csv",           
        base_path / "data.csv" / "data.csv", 
    ]
    data_path = None
    for p in possible_paths:
        if p.exists() and p.is_file():
            data_path = p
            break
    if data_path is None:
        raise FileNotFoundError("data.csv dosyasi bulunamadi!")
    df = pd.read_csv(data_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    print(f"Veri yuklendi: data.csv")
    return df

def explore_data(df):
    print("\nVERI KESFI")
    print(f"Satir sayisi: {len(df)}, Sutun sayisi: {len(df.columns)}")
    print(f"Eksik deger: {df.isnull().sum().sum()} adet")
    vc = df['diagnosis'].value_counts()
    print(f"Sinif dagilimi: B={vc.get('B', 0)}, M={vc.get('M', 0)}")

def preprocess_data(df):
    df = df.copy()
    cols_to_drop = [c for c in ["id", "Unnamed: 32"] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)  # M=1, B=0
    
    if X.isnull().any().any():
        X = X.fillna(X.median())
    
    return X, y_encoded, le

def main():

    df = load_data()
    explore_data(df)
    
    print("\nVERI ON ISLEME")
    X, y, le = preprocess_data(df)
    print(f"Ozellik sayisi: {X.shape[1]}")
    print(f"Ornek sayisi: {X.shape[0]}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nMODEL EGITIMI - Lojistik Regresyon")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    print("\nDEGERLENDIRME METRIKLERI")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1)  
    recall = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    
    print(f"Accuracy (Dogruluk):    {accuracy:.4f}")
    print(f"Precision (Kesinlik):   {precision:.4f}")
    print(f"Recall (Duyarlilik):    {recall:.4f}")
    print(f"F1-Score:               {f1:.4f}")
    
    print("\nConfusion Matrix (Gercek vs Tahmin):")
    cm = confusion_matrix(y_test, y_pred)
    print(f"              Tahmin: B    Tahmin: M")
    print(f"Gercek: B      {cm[0][0]:>6}      {cm[0][1]:>6}")
    print(f"Gercek: M      {cm[1][0]:>6}      {cm[1][1]:>6}")
    
    print("\nISLEM TAMAMLANDI")

if __name__ == "__main__":
    main()
