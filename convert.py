'''import xml.etree.ElementTree as ET
import json

# KML namespace
ns = {"kml": "http://www.opengis.net/kml/2.2"}

# Load KML file
tree = ET.parse("data/chennai_swd_map_2023.kml")
root = tree.getroot()

# Find all Placemark elements
placemarks = root.findall(".//kml:Placemark", ns)

features = []

for pm in placemarks:
    name = pm.find("kml:name", ns)
    name_text = name.text if name is not None else "SWD Segment"

    # Find LineString coordinates
    linestring = pm.find(".//kml:LineString/kml:coordinates", ns)

    if linestring is None:
        continue  # skip non-line features

    coord_text = linestring.text.strip()
    coord_pairs = coord_text.split()

    coords = []
    for pair in coord_pairs:
        lon, lat, *_ = pair.split(",")
        coords.append([float(lon), float(lat)])

    # Build GeoJSON Feature
    feature = {
        "type": "Feature",
        "geometry": {
            "type": "LineString",
            "coordinates": coords
        },
        "properties": {
            "name": name_text
        }
    }

    features.append(feature)

# Final GeoJSON
geojson = {
    "type": "FeatureCollection",
    "features": features
}

# Save output
with open("data/drainage_network.geojson", "w", encoding="utf-8") as f:
    json.dump(geojson, f)

print(f"✅ Converted {len(features)} drainage segments to GeoJSON successfully!")'''
import geopandas as gpd
import pandas as pd

# Load ward boundary GeoJSON
wards = gpd.read_file("data/chennai_wards_2022.geojson")

# Clean ward number from ward boundary file
# Your ward boundary file stores ward number inside "name" field
wards["Ward_No"] = wards["name"].astype(str).str.strip().astype(int)

# Load CSV containing Zone + Ward names
lookup = pd.read_csv("data/chennai_ward_zone_list.csv")

# Ensure Ward_No is integer for correct join
lookup["Ward_No"] = lookup["Ward_No"].astype(int)

# Merge spatial wards with lookup table
wards_named = wards.merge(lookup, on="Ward_No", how="left")

# Save final enriched GeoJSON
wards_named.to_file("data/chennai_wards_named.geojson", driver="GeoJSON")

print("✅ Ward boundaries successfully enriched with Zone and Ward names!")

