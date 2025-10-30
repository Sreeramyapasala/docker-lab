# Import necessary libraries
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path
import pandas as pd

if __name__ == "__main__":
    # Load the Wine dataset (our custom modification)
    wine = load_wine()
    X, y = wine.data, wine.target

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest classifier
    model = RandomForestClassifier(n_estimators=120, random_state=42)  # slight change too
    model.fit(X_train, y_train)

    # Save the model
    model_path = Path(__file__).parent / "wine_model.pkl"
    joblib.dump(model, model_path)

    # Predict on test
    y_pred = model.predict(X_test)

    # Save predictions to CSV
    df = pd.DataFrame({
        "actual": y_test,
        "predicted": y_pred
    })
    csv_path = Path(__file__).parent / "wine_predictions.csv"
    df.to_csv(csv_path, index=False)

    print("✅ Wine Model trained successfully!")
    print(f"✅ Model saved to: {model_path}")
    print(f"✅ Predictions saved to: {csv_path}")