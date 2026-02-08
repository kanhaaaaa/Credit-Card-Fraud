import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🛡️  CREDIT CARD FRAUD DETECTION - MODEL TRAINING")
print("=" * 60)

# Load dataset
print("\n📂 Loading fraud detection dataset...")
try:
    df = pd.read_csv('fraud_detection_dataset_large.csv')
    print(f"✅ Dataset loaded successfully!")
    print(f"   Total records: {len(df)}")
    print(f"   Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
except FileNotFoundError:
    print("❌ Error: fraud_detection_dataset.csv not found!")
    exit()

# Feature Engineering
print("\n⚙️  Feature Engineering...")
X = df.drop(['transaction_id', 'is_fraud'], axis=1)
y = df['is_fraud']

print(f"   Features: {list(X.columns)}")

# Encode merchant category
le = LabelEncoder()
X['merchant_category'] = le.fit_transform(X['merchant_category'])
print(f"   Merchant categories encoded: {len(le.classes_)} categories")

# Normalize features
print("\n📊 Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Train-Test Split
print("\n🔀 Splitting data (80-20)...")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")

# Train Models
print("\n" + "=" * 60)
print("🤖 TRAINING MACHINE LEARNING MODELS")
print("=" * 60)

# Model 1: Random Forest
print("\n1️⃣  Random Forest Classifier")
print("-" * 40)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)

print(f"   ✓ Accuracy:  {rf_accuracy:.4f}")
print(f"   ✓ Precision: {rf_precision:.4f}")
print(f"   ✓ Recall:    {rf_recall:.4f}")
print(f"   ✓ F1-Score:  {rf_f1:.4f}")
print(f"   ✓ ROC-AUC:   {rf_auc:.4f}")

# Model 2: Gradient Boosting
print("\n2️⃣  Gradient Boosting Classifier")
print("-" * 40)
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_prob = gb_model.predict_proba(X_test)[:, 1]

gb_accuracy = accuracy_score(y_test, gb_pred)
gb_precision = precision_score(y_test, gb_pred)
gb_recall = recall_score(y_test, gb_pred)
gb_f1 = f1_score(y_test, gb_pred)
gb_auc = roc_auc_score(y_test, gb_prob)

print(f"   ✓ Accuracy:  {gb_accuracy:.4f}")
print(f"   ✓ Precision: {gb_precision:.4f}")
print(f"   ✓ Recall:    {gb_recall:.4f}")
print(f"   ✓ F1-Score:  {gb_f1:.4f}")
print(f"   ✓ ROC-AUC:   {gb_auc:.4f}")

# Model 3: Logistic Regression
print("\n3️⃣  Logistic Regression")
print("-" * 40)
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_prob = lr_model.predict_proba(X_test)[:, 1]

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_prob)

print(f"   ✓ Accuracy:  {lr_accuracy:.4f}")
print(f"   ✓ Precision: {lr_precision:.4f}")
print(f"   ✓ Recall:    {lr_recall:.4f}")
print(f"   ✓ F1-Score:  {lr_f1:.4f}")
print(f"   ✓ ROC-AUC:   {lr_auc:.4f}")

# Ensemble: Average Voting
print("\n🎯 Ensemble Model (Average Voting)")
print("-" * 40)
ensemble_prob = (rf_prob + gb_prob + lr_prob) / 3
ensemble_pred = (ensemble_prob > 0.5).astype(int)

ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
ensemble_precision = precision_score(y_test, ensemble_pred)
ensemble_recall = recall_score(y_test, ensemble_pred)
ensemble_f1 = f1_score(y_test, ensemble_pred)
ensemble_auc = roc_auc_score(y_test, ensemble_prob)

print(f"   ✓ Accuracy:  {ensemble_accuracy:.4f}")
print(f"   ✓ Precision: {ensemble_precision:.4f}")
print(f"   ✓ Recall:    {ensemble_recall:.4f}")
print(f"   ✓ F1-Score:  {ensemble_f1:.4f}")
print(f"   ✓ ROC-AUC:   {ensemble_auc:.4f}")

# Save Models
print("\n" + "=" * 60)
print("💾 SAVING MODELS")
print("=" * 60)

try:
    joblib.dump(rf_model, 'fraud_rf_model.pkl')
    print("   ✓ Random Forest model saved")
    
    joblib.dump(gb_model, 'fraud_gb_model.pkl')
    print("   ✓ Gradient Boosting model saved")
    
    joblib.dump(lr_model, 'fraud_lr_model.pkl')
    print("   ✓ Logistic Regression model saved")
    
    joblib.dump(scaler, 'fraud_scaler.pkl')
    print("   ✓ Scaler saved")
    
    joblib.dump(le, 'fraud_label_encoder.pkl')
    print("   ✓ Label encoder saved")
    
    print("\n✅ All models saved successfully!")
except Exception as e:
    print(f"❌ Error saving models: {e}")

# Feature Importance
print("\n" + "=" * 60)
print("📊 FEATURE IMPORTANCE")
print("=" * 60)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nRandom Forest Feature Importance:")
for idx, row in feature_importance.iterrows():
    print(f"   {row['feature']:.<30} {row['importance']:.4f}")

print("\n" + "=" * 60)
print("✨ TRAINING COMPLETE!")
print("=" * 60)
print("\n📝 Next Steps:")
print("   1. Run: python app.py")
print("   2. Open: http://localhost:5000")
print("   3. Analyze transactions using the web interface!")
print("\n" + "=" * 60)
