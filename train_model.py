import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

df = pd.read_csv("dataset.csv")
df['control_target'] = ((df['CAT'] >= 20) | (df['SGRQ'] >= 50) | (df['MWT1Best'] < 350)).astype(int)

features = ['AGE','PackHistory','MWT1Best','FVC','FVCPRED','CAT','HAD','SGRQ',
            'gender','smoking','Diabetes','muscular','hypertension','AtrialFib','IHD']
X = df[features].fillna(df[features].median(numeric_only=True))

y_sev = df['copd']
Xtr, Xte, ytr, yte = train_test_split(X, y_sev, test_size=0.2, random_state=42, stratify=y_sev)
model_sev = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
model_sev.fit(Xtr, ytr)
print("Severity Accuracy:", round(accuracy_score(yte, model_sev.predict(Xte))*100, 1), "%")
print(classification_report(yte, model_sev.predict(Xte)))

y_control = df['control_target']
Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y_control, test_size=0.2, random_state=42, stratify=y_control)
model_control = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
model_control.fit(Xtr2, ytr2)
print("Control Accuracy:", round(accuracy_score(yte2, model_control.predict(Xte2))*100, 1), "%")

with open("model.pkl", "wb") as f:
    pickle.dump({'severity': model_sev, 'control': model_control, 'features': features}, f)
print("Saved model.pkl")