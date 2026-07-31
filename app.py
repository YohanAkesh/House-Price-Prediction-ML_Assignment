import pickle
import os
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Models", "stacking_ridge_optuna.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

MEAN = {
    "IncomeLevel":        3.878039,
    "PropertyAge":        28.610537,
    "TotalRooms":         5.438299,
    "TotalBedrooms":      1.096999,
    "NeighborhoodPop":    1425.357489,
    "AvgOccupancy":       3.110164,
    "RoomsPerHousehold":  1.979685,
    "BedroomsRatio":      0.212760,
    "Latitude":           35.653078,
    "Longitude":          -119.590943,
}

STD = {
    "IncomeLevel":        1.910580,
    "PropertyAge":        12.604955,
    "TotalRooms":         2.426364,
    "TotalBedrooms":      0.442237,
    "NeighborhoodPop":    1141.329705,
    "AvgOccupancy":       12.077148,
    "RoomsPerHousehold":  1.104082,
    "BedroomsRatio":      0.057553,
    "Latitude":           2.139780,
    "Longitude":          2.006290,
}


AGE_BIN_MAP = {"Newer": 0.0, "Medium": 1.0, "Long-term": 2.0}

AGE_BIN_MEAN = 1.013
AGE_BIN_STD  = 0.420


def scale(value, key):
    return (value - MEAN[key]) / STD[key]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        income_level       = float(data["IncomeLevel"])
        property_age       = float(data["PropertyAge"])
        total_rooms        = float(data["TotalRooms"])
        total_bedrooms     = float(data["TotalBedrooms"])
        neighborhood_pop   = float(data["NeighborhoodPop"])
        avg_occupancy      = float(data["AvgOccupancy"])
        rooms_per_hh       = float(data["RoomsPerHousehold"])
        bedrooms_ratio     = float(data["BedroomsRatio"])
        age_bin_label      = data["property_age_bins"]   
        latitude           = float(data["Latitude"])
        longitude          = float(data["Longitude"])

        age_bin_encoded = AGE_BIN_MAP.get(age_bin_label, 1.0)
        age_bin_scaled  = (age_bin_encoded - AGE_BIN_MEAN) / AGE_BIN_STD

        features = np.array([[
            scale(income_level,     "IncomeLevel"),
            scale(property_age,     "PropertyAge"),
            scale(total_rooms,      "TotalRooms"),
            scale(total_bedrooms,   "TotalBedrooms"),
            scale(neighborhood_pop, "NeighborhoodPop"),
            scale(avg_occupancy,    "AvgOccupancy"),
            scale(rooms_per_hh,     "RoomsPerHousehold"),
            scale(bedrooms_ratio,   "BedroomsRatio"),
            age_bin_scaled,
            scale(latitude,         "Latitude"),
            scale(longitude,        "Longitude"),
        ]])

        prediction = float(model.predict(features)[0])
       
        predicted_price = round(prediction * 100_000, 2)

        return jsonify({"success": True, "prediction": predicted_price, "raw": prediction})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
