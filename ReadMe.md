Modifications I Made

1.Replaced dataset

Original lab used load_iris()

I changed to load_wine() dataset
(different features & classification problem)

2.Enhanced model pipeline

Trained RandomForest on Wine dataset

Increased trees from default to 120 (n_estimators=120)

3.Added output artifacts

Saved trained model → wine_model.pkl

Saved predictions to CSV → wine_predictions.csv

4.Added new dependency

Included pandas in requirements.txt to support CSV export

5.Improved script output

Added success messages showing file paths

Provides real ML output instead of only console print

6.Verified Docker workflow

Container builds and runs successfully using: