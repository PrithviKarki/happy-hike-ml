import pandas as pd
import numpy as np
import pickle
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train_advanced_pipeline():
    # 1. Load your custom data
    df = pd.read_csv('data/Custom_Trails.csv')
    X = df[['Length', 'Elevation_Gain', 'Popularity']]
    y = df['Difficulty']

    # 2. Pre-processing (Standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Unsupervised: PCA (Dimensionality Reduction)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # 4. Unsupervised: K-Means (Clustering)
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_pca)
    
    # Add clusters back to features for the supervised step
    X_final = np.column_stack((X_pca, clusters))

    # --- NEW: Train/Test Split (80% Training, 20% Testing) ---
    X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42)

    # 5. Traditional ML: Random Forest (Train & Evaluate)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train) # Train on the 80%
    rf_predictions = rf.predict(X_test) # Test on the 20%
    
    print("\n" + "="*40)
    print("🌲 RANDOM FOREST EVALUATION METRICS")
    print("="*40)
    print(classification_report(y_test, rf_predictions))

    # 6. Traditional ML: Support Vector Machine (Train & Evaluate)
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train, y_train) # Train on the 80%
    svm_predictions = svm.predict(X_test) # Test on the 20%
    
    print("\n" + "="*40)
    print("📈 SUPPORT VECTOR MACHINE METRICS")
    print("="*40)
    print(classification_report(y_test, svm_predictions))

    # Save all artifacts
    artifacts = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "rf_model": rf,
        "svm_model": svm
    }
    with open('models/advanced_ml.pkl', 'wb') as f:
        pickle.dump(artifacts, f)
    print("\nAdvanced Pipeline Trained & Evaluated Successfully!")

def predict_custom(length, elev, pop):
    with open('models/advanced_ml.pkl', 'rb') as f:
        art = pickle.load(f)
    
    # Process through the same pipeline
    scaled = art['scaler'].transform([[length, elev, pop]])
    pca_data = art['pca'].transform(scaled)
    cluster = art['kmeans'].predict(pca_data)
    final_input = np.column_stack((pca_data, cluster))
    
    # Get predictions from both models
    rf_pred = str(art['rf_model'].predict(final_input)[0])
    svm_pred = str(art['svm_model'].predict(final_input)[0])
    
    return f"Random Forest: {rf_pred} | SVM: {svm_pred}"

if __name__ == "__main__":
    train_advanced_pipeline()