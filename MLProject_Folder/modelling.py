import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn

# Memuat data hasil preprocessing
df = pd.read_csv('namadataset_preprocessing/heart_cleaned.csv')
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Mengaktifkan autolog (Syarat Basic)
mlflow.autolog()

with mlflow.start_run(run_name="Baseline_Model"):
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Training Basic selesai dengan autolog.")