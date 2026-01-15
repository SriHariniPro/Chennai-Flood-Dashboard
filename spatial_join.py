import geopandas as gpd

points = gpd.read_file("data/inundation_points.geojson")
wards = gpd.read_file("data/chennai_wards_2022.geojson")

points = points.set_crs(epsg=4326)
wards = wards.set_crs(epsg=4326)

# Spatial join
joined = gpd.sjoin(points, wards, how="left", predicate="within")

# Copy ward polygon 'name' field into a clean 'ward' column
joined["ward"] = joined["name"]

# Save clean output
joined.to_file("data/inundation_points_with_wards.geojson", driver="GeoJSON")

print("✅ Flood points correctly assigned ward names")
