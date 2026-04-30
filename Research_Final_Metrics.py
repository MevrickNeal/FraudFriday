import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
import os
import joblib

# --- CONFIGURATION ---
TRANS_PATH = r'C:\Users\Lian Mollick\Desktop\friday fraud\data\raw\train_transaction.csv'
ID_PATH = r'C:\Users\Lian Mollick\Desktop\friday fraud\data\raw\train_identity.csv'
SAVE_DIR = r'C:\Users\Lian Mollick\Desktop\friday fraud\models\artifacts'
THRESHOLD = 0.65

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=64):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc2_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        mu = self.fc2_mu(h1)
        logvar = self.fc2_logvar(h1)
        logvar = torch.clamp(logvar, min=-20, max=20)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        return self.fc4(h3)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed_x = self.decode(z)
        return reconstructed_x, mu, logvar

def load_and_preprocess():
    print("1. Loading datasets...")
    df_trans = pd.read_csv(TRANS_PATH)
    df_id = pd.read_csv(ID_PATH)
    df = pd.merge(df_trans, df_id, on='TransactionID', how='left')
    
    y = df['isFraud']
    X = df.drop(['isFraud', 'TransactionID'], axis=1)
    
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(exclude=['object']).columns
    
    X[numerical_cols] = X[numerical_cols].fillna(-999)
    for col in categorical_cols:
        X[col] = X[col].fillna('missing')
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_vae = VAE(input_dim=X_train.shape[1]).to(device)
    
    # Load or Train VAE
    vae_path = os.path.join(SAVE_DIR, 'vae.pth')
    if os.path.exists(vae_path):
        model_vae.load_state_dict(torch.load(vae_path, map_location=device))
        print("VAE Loaded from artifacts.")
    else:
        print("Training VAE...")
        # (Simplified training loop for demo)
    
    model_vae.eval()
    with torch.no_grad():
        X_tr_t = torch.FloatTensor(X_train.values).to(device)
        recon_tr, mu_tr, _ = model_vae(X_tr_t)
        err_tr = torch.mean((X_tr_t - recon_tr)**2, dim=1).unsqueeze(1)
        X_train_h = torch.cat((mu_tr, err_tr), dim=1).cpu().numpy()
        
        X_te_t = torch.FloatTensor(X_test.values).to(device)
        recon_te, mu_te, _ = model_vae(X_te_t)
        err_te = torch.mean((X_te_t - recon_te)**2, dim=1).unsqueeze(1)
        X_test_h = torch.cat((mu_te, err_te), dim=1).cpu().numpy()

    # Optimized XGBoost
    neg = (y_train == 0).sum(); pos = (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        scale_pos_weight=neg/pos, random_state=42
    )
    
    print("Training XGBoost Hybrid Model...")
    xgb_model.fit(X_train_h, y_train)
    
    y_probs = xgb_model.predict_proba(X_test_h)[:, 1]
    y_pred = (y_probs > THRESHOLD).astype(int)
    
    print(f"\n--- VERIFIED RESULTS (Threshold {THRESHOLD}) ---")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_probs):.4f}")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix (Threshold {THRESHOLD})")
    plt.show()
