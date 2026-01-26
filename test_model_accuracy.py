import geopandas as gpd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load data
gdf = gpd.read_file("data/inundation_points_with_wards.geojson")

depth_col = [col for col in gdf.columns if "depth" in col.lower()][0]

# Create synthetic rainfall
gdf["rainfall"] = gdf[depth_col] * 12 + np.random.normal(0, 5, len(gdf))

X = gdf[["rainfall"]].values
y = gdf[depth_col].values

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy Results
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))
