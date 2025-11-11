import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, accuracy_score,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Try import XGBoost if available
try:
	from xgboost import XGBClassifier
	XGB_AVAILABLE = True
except Exception:
	XGB_AVAILABLE = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_PATH = "T_ONTIME_MARKETING.csv"

# 1) Load data
print("Loading data for ML...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded: {len(df):,} rows, {len(df.columns)} columns")

# 2) Create label (chance of delay) – define delayed if ARR_DELAY > 15
if 'ARR_DELAY' not in df.columns:
	raise ValueError("ARR_DELAY column not found. Cannot create delay label.")

df['is_delayed'] = (df['ARR_DELAY'] > 15).astype(int)

# 3) Basic time fields
if 'FL_DATE' in df.columns:
	df['FL_DATE'] = pd.to_datetime(df['FL_DATE'], errors='coerce')
	df['YEAR'] = df['FL_DATE'].dt.year
	df['MONTH'] = df['FL_DATE'].dt.month
else:
	# fallback if not present
	df['YEAR'] = df.get('YEAR', 2024)
	df['MONTH'] = 1

# 4) Feature set
# Avoid leakage: do NOT use ARR_DELAY or any arrival-realized fields.
# We CAN use scheduled times and historic static info.
# Selected numeric features (available before departure):
num_features = []
for col in ['CRS_DEP_TIME', 'CRS_ARR_TIME', 'DISTANCE', 'CRS_ELAPSED_TIME', 'DAY_OF_MONTH', 'DAY_OF_WEEK', 'MONTH']:
	if col in df.columns:
		num_features.append(col)

# Selected categorical features (limited to avoid explosion)
cat_candidates = []
for col in ['MKT_UNIQUE_CARRIER', 'ORIGIN_CITY_NAME', 'DEST_CITY_NAME']:
	if col in df.columns:
		cat_candidates.append(col)

# Keep rows with non-null label and features
feature_cols = num_features + cat_candidates

df_model = df[feature_cols + ['is_delayed']].dropna()

# Optional: sample to manageable size for training speed
MAX_ROWS = 300000
if len(df_model) > MAX_ROWS:
	df_model = df_model.sample(MAX_ROWS, random_state=RANDOM_STATE)

X = df_model[feature_cols]
y = df_model['is_delayed']

# 5) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 6) Preprocessing
numeric_transformer = Pipeline(steps=[
	('scaler', StandardScaler())
])

# Handle sklearn version differences for OneHotEncoder arg name
try:
	categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
except TypeError:
	categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse=True)

preprocessor = ColumnTransformer(
	transformers=[
		('num', numeric_transformer, num_features),
		('cat', categorical_transformer, cat_candidates),
	]
)

# 7) Models
models = {
	'LogisticRegression': LogisticRegression(max_iter=200, n_jobs=None, random_state=RANDOM_STATE),
	'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE),
	'GradientBoosting': GradientBoostingClassifier(random_state=RANDOM_STATE)
}

if XGB_AVAILABLE:
	models['XGBoost'] = XGBClassifier(
		n_estimators=400,
		learning_rate=0.07,
		max_depth=6,
		subsample=0.9,
		colsample_bytree=0.9,
		random_state=RANDOM_STATE,
		verbosity=0,
		n_jobs=-1,
		reg_lambda=1.0
	)

# 8) Train and evaluate
metrics_rows = []
roc_curves = {}
pr_curves = {}

for name, clf in models.items():
	print(f"\nTraining {name}...")
	pipeline = Pipeline(steps=[('prep', preprocessor), ('clf', clf)])
	pipeline.fit(X_train, y_train)
	
	# Probabilities for ROC/PR
	if hasattr(pipeline.named_steps['clf'], 'predict_proba'):
		probs = pipeline.predict_proba(X_test)[:, 1]
	else:
		# fallback to decision_function then min-max scale
		if hasattr(pipeline.named_steps['clf'], 'decision_function'):
			scores = pipeline.decision_function(X_test)
			probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
		else:
			probs = pipeline.predict(X_test)  # worst-case fallback
	
	y_pred = (probs >= 0.5).astype(int)

	rocauc = roc_auc_score(y_test, probs)
	prauc = average_precision_score(y_test, probs)
	f1 = f1_score(y_test, y_pred)
	prec = precision_score(y_test, y_pred)
	rec = recall_score(y_test, y_pred)
	acc = accuracy_score(y_test, y_pred)
	cm = confusion_matrix(y_test, y_pred)

	metrics_rows.append({
		'model': name,
		'roc_auc': rocauc,
		'pr_auc': prauc,
		'f1': f1,
		'precision': prec,
		'recall': rec,
		'accuracy': acc,
		'tn': cm[0,0], 'fp': cm[0,1], 'fn': cm[1,0], 'tp': cm[1,1]
	})

	# curves
	fpr, tpr, _ = roc_curve(y_test, probs)
	prec_curve, rec_curve, _ = precision_recall_curve(y_test, probs)
	roc_curves[name] = (fpr, tpr)
	pr_curves[name] = (rec_curve, prec_curve)

# 9) Save metrics
metrics_df = pd.DataFrame(metrics_rows).sort_values(by=['roc_auc', 'pr_auc', 'f1'], ascending=False)
metrics_df.to_csv('model_metrics.csv', index=False)
print("\nSaved model metrics to model_metrics.csv")
print(metrics_df)

# 10) Plot ROC curves
plt.figure(figsize=(9, 7))
for name, (fpr, tpr) in roc_curves.items():
	plt.plot(fpr, tpr, label=f"{name}")
plt.plot([0,1],[0,1],'k--', alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Flight Delay Probability')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

# 11) Plot Precision-Recall curves
plt.figure(figsize=(9, 7))
for name, (rec, prec) in pr_curves.items():
	plt.plot(rec, prec, label=f"{name}")
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves - Flight Delay Probability')
plt.legend()
plt.tight_layout()
plt.savefig('pr_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nSaved ROC curves to roc_curves.png and PR curves to pr_curves.png")

# 12) Bar chart of key metrics
plt.figure(figsize=(10, 6))
plot_df = metrics_df.set_index('model')[['roc_auc','pr_auc','f1']]
plot_df.plot(kind='bar')
plt.title('Model Comparison: ROC AUC, PR AUC, F1')
plt.ylabel('Score')
plt.ylim(0, 1.0)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved model comparison bar chart to model_comparison.png")
