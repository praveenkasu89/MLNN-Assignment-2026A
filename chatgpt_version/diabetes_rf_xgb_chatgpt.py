"""Reproducible cleaning, EDA, Random Forest and XGBoost analysis.
Run: python diabetes_ml_analysis.py
Input: MLNN_assignment_data_2026A.xlsx in the same folder.
All original data records are retained; invalid/missing values are imputed, not rows removed.
"""
from pathlib import Path
import re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'MLNN_assignment_data_2026A.xlsx'
OUT = ROOT / 'MLNN_results'
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

# ---------- 1. Read and clean without dropping any data records ----------
raw = pd.read_excel(INPUT, header=None, dtype=object)
# The workbook contains a blank first row, followed by an embedded header row.
header_idx = next(i for i in range(min(5, len(raw))) if str(raw.iloc[i, 0]).strip().lower() == 'pregnancies')
headers = [str(x).strip() for x in raw.iloc[header_idx].tolist()]
data = raw.iloc[header_idx + 1:].copy()
data.columns = headers
# Discard only fully blank spreadsheet padding rows; these are not data records.
data = data.loc[~data.apply(lambda row: all(pd.isna(v) or str(v).strip()=='' for v in row), axis=1)].copy()
rows_before = len(data)

# Standardise column labels.
rename = {
 'Pregnancies':'Pregnancies', 'glucose_level (mg/dL)':'Glucose',
 'Blood Pressure':'BloodPressure', 'SKIN_THICKNESS':'SkinThickness',
 'Insulin (mu U/ml)':'Insulin', 'BMI':'BMI',
 'Diabetes_Pedigree_Func':'DiabetesPedigreeFunction', 'Age':'Age',
 'Outcome / Target':'Outcome'
}
data = data.rename(columns=rename)
feature_cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']

def clean_numeric(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().lower().replace(',', '.')
    if s in {'', '?', 'missing', 'nan', 'none', 'null', 'na', 'n/a', '-'}: return np.nan
    s = s.replace('"','').replace("'",'')
    s = re.sub(r'\s*(mg/dl|mmhg|kg/m2|kg/m²|mu u/ml|µu/ml)\s*', '', s, flags=re.I)
    s = re.sub(r'[^0-9eE+\-.]', '', s)
    try: return float(s) if s not in {'','-','.'} else np.nan
    except ValueError: return np.nan

for c in feature_cols:
    data[c] = data[c].map(clean_numeric)

# Normalise mixed text/numeric target labels.
def clean_target(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().lower().replace('"','').replace("'",'')
    mapping = {'positive':1, 'pos':1, 'yes':1, 'true':1, '1':1,
               'negative':0, 'neg':0, 'no':0, 'false':0, '0':0}
    return mapping.get(s, np.nan)
data['Outcome'] = data['Outcome'].map(clean_target)

# Treat physiologically impossible values and zero-coded missing measurements as missing.
# Zero pregnancies is valid. Zero glucose, blood pressure, skin thickness, insulin and BMI
# are not plausible measurements in this dataset and are therefore imputed below.
for c in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
    data.loc[data[c] <= 0, c] = np.nan
# Broad plausibility checks; values outside these ranges are retained as rows but marked missing.
ranges = {'Pregnancies':(0,20), 'Glucose':(1,300), 'BloodPressure':(1,150),
          'SkinThickness':(1,100), 'Insulin':(1,1000), 'BMI':(1,80),
          'DiabetesPedigreeFunction':(0,3), 'Age':(1,120)}
for c,(lo,hi) in ranges.items():
    data.loc[(data[c] < lo) | (data[c] > hi), c] = np.nan

# Outcome must be known to train supervised models. Keep all rows in cleaned file;
# unknown labels remain blank and are excluded only from model fitting/evaluation.
cleaned = data.copy()
cleaned.to_excel(OUT/'cleaned_data.xlsx', index=False)

# Model dataset: preserve original row count in cleaned file; use labelled rows for ML.
model_data = cleaned.dropna(subset=['Outcome']).copy()
X = model_data[feature_cols]
y = model_data['Outcome'].astype(int)

# ---------- 2. EDA ----------
sns.set_theme(style='whitegrid')
plt.figure(figsize=(7,5))
class_counts = y.map({0:'Negative (0)',1:'Positive (1)'}).value_counts().reindex(['Negative (0)','Positive (1)'])
ax = class_counts.plot(kind='bar')
ax.set_xticklabels(class_counts.index, rotation=0)
ax.set(title='Class Balance: Diabetes Outcome', xlabel='Outcome class', ylabel='Number of records')
for p in ax.patches: ax.annotate(f'{int(p.get_height())}', (p.get_x()+p.get_width()/2,p.get_height()), ha='center', va='bottom')
plt.tight_layout(); plt.savefig(OUT/'01_class_balance.png', dpi=180); plt.close()

fig, axes = plt.subplots(2,4,figsize=(16,8))
for c,ax in zip(feature_cols, axes.flat):
    ax.hist(cleaned[c].dropna(), bins=25, edgecolor='black', alpha=0.75)
    if cleaned[c].dropna().nunique() > 2:
        from scipy.stats import gaussian_kde
        vals = cleaned[c].dropna().to_numpy(dtype=float)
        if len(vals) > 2:
            kde = gaussian_kde(vals)
            xs = np.linspace(vals.min(), vals.max(), 150)
            ax.plot(xs, kde(xs) * len(vals) * (xs[1]-xs[0]) * 25, linewidth=1.5)
    ax.set_title(f'Distribution of {c}'); ax.set_xlabel(c); ax.set_ylabel('Frequency')
fig.suptitle('Feature Distributions After Numeric Cleaning', fontsize=16)
fig.tight_layout(); fig.savefig(OUT/'02_feature_distributions.png', dpi=180); plt.close(fig)

plt.figure(figsize=(10,8))
sns.heatmap(model_data[feature_cols+['Outcome']].corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Correlation Heatmap of Features and Outcome'); plt.tight_layout(); plt.savefig(OUT/'03_correlation_heatmap.png', dpi=180); plt.close()

# ---------- 3. Train/tune/evaluate both models on two stratified splits ----------
param_rf = {
 'model__n_estimators':[150,250,400,600],
 'model__max_depth':[None,5,8,12,18],
 'model__min_samples_split':[2,5,10],
 'model__min_samples_leaf':[1,2,4],
 'model__max_features':['sqrt',0.7]
}
param_xgb = {
 'model__n_estimators':[100,200,300,450],
 'model__max_depth':[2,3,4,5],
 'model__learning_rate':[0.02,0.05,0.1],
 'model__subsample':[0.75,0.9,1.0],
 'model__colsample_bytree':[0.75,0.9,1.0],
 'model__min_child_weight':[1,3,5],
 'model__reg_lambda':[1,3,5]
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
results=[]; fitted={}; best_xgb_8020=None; best_xgb_params=None
for split_name, test_size in [('80_20',0.20),('70_30',0.30)]:
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size,random_state=RANDOM_STATE,stratify=y)
    for model_name, estimator, params, n_iter in [
        ('Random Forest',RandomForestClassifier(random_state=RANDOM_STATE,class_weight='balanced'),param_rf,10),
        ('XGBoost',XGBClassifier(random_state=RANDOM_STATE,eval_metric='logloss',objective='binary:logistic',
             n_jobs=1,verbosity=0),param_xgb,10)]:
        pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('model',estimator)])
        search=RandomizedSearchCV(pipe,params,n_iter=n_iter,scoring='roc_auc',cv=cv,
                                  random_state=RANDOM_STATE,n_jobs=-1,refit=True)
        search.fit(X_train,y_train)
        pred=search.best_estimator_.predict(X_test)
        proba=search.best_estimator_.predict_proba(X_test)[:,1]
        metrics={'Split':split_name,'Model':model_name,'Accuracy':accuracy_score(y_test,pred),
                 'Precision':precision_score(y_test,pred,zero_division=0),
                 'Recall':recall_score(y_test,pred,zero_division=0),
                 'F1':f1_score(y_test,pred,zero_division=0),
                 'ROC_AUC':roc_auc_score(y_test,proba),
                 'Best_CV_ROC_AUC':search.best_score_,
                 'Best_Parameters':str(search.best_params_)}
        results.append(metrics); fitted[(split_name,model_name)]=(search.best_estimator_,X_test,y_test,pred,proba)
        # Confusion matrix plot for each model/split.
        fig,ax=plt.subplots(figsize=(5.5,4.5))
        ConfusionMatrixDisplay(confusion_matrix(y_test,pred),display_labels=['Negative','Positive']).plot(
            ax=ax,cmap='Blues',colorbar=False,values_format='d')
        ax.set_title(f'{model_name} — {split_name.replace("_"," train/test ")}')
        fig.tight_layout(); fig.savefig(OUT/f'04_cm_{model_name.lower().replace(" ","_")}_{split_name}.png',dpi=180); plt.close(fig)
        if split_name=='80_20' and model_name=='XGBoost':
            best_xgb_8020=search.best_estimator_; best_xgb_params=search.best_params_

results_df=pd.DataFrame(results)
results_df.to_csv(OUT/'model_metrics.csv',index=False)

# ---------- 4. XGBoost log-loss versus boosting rounds (80:20 split) ----------
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=RANDOM_STATE,stratify=y)
imputer=SimpleImputer(strategy='median')
Xt=imputer.fit_transform(X_train); Xv=imputer.transform(X_test)
# Use tuned hyperparameters selected on the 80:20 training set.
params={k.replace('model__',''):v for k,v in best_xgb_params.items()}
curve_model=XGBClassifier(**params,random_state=RANDOM_STATE,eval_metric='logloss',
                          objective='binary:logistic',n_jobs=1,verbosity=0)
curve_model.fit(Xt,y_train,eval_set=[(Xt,y_train),(Xv,y_test)],verbose=False)
evals=curve_model.evals_result()
plt.figure(figsize=(8,5))
plt.plot(evals['validation_0']['logloss'],label='Training log-loss')
plt.plot(evals['validation_1']['logloss'],label='Test-set log-loss (diagnostic)')
plt.xlabel('Boosting round'); plt.ylabel('Log-loss'); plt.title('XGBoost Loss vs Boosting Round (80:20 split)')
plt.legend(); plt.tight_layout(); plt.savefig(OUT/'05_loss_vs_epoch.png',dpi=180); plt.close()

# ---------- 5. Summary ----------
summary=[]
summary.append(f'Original data records retained in cleaned file: {rows_before}')
summary.append(f'Rows with labelled outcomes used for supervised ML: {len(model_data)}')
summary.append(f'Rows with missing/invalid target retained but not used for supervised ML: {len(cleaned)-len(model_data)}')
summary.append('Primary selection metric: ROC-AUC, because it evaluates ranking across thresholds and is more informative than accuracy alone when classes are imbalanced.')
summary.append('Also inspect recall and F1: recall matters for limiting missed positive cases; F1 balances precision and recall.')
for _,r in results_df.iterrows():
    summary.append(f"{r['Split']} | {r['Model']}: Accuracy={r['Accuracy']:.3f}, Precision={r['Precision']:.3f}, Recall={r['Recall']:.3f}, F1={r['F1']:.3f}, ROC-AUC={r['ROC_AUC']:.3f}, CV ROC-AUC={r['Best_CV_ROC_AUC']:.3f}")
best=results_df.sort_values(['ROC_AUC','F1'],ascending=False).iloc[0]
summary.append(f"Best observed test result by ROC-AUC (tie-break F1): {best['Model']} on {best['Split']} (ROC-AUC={best['ROC_AUC']:.3f}, F1={best['F1']:.3f}).")
(OUT/'analysis_summary.txt').write_text('\n'.join(summary),encoding='utf-8')
print('\n'.join(summary))
print('\nOUTPUTS:',OUT)
