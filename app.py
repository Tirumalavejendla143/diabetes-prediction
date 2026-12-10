
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load saved ML models
bundle = joblib.load("models/diabetes_models.pkl")

imputer = bundle["imputer"]
scaler = bundle["scaler"]

models = {
    "Naive Bayes": bundle["naive_bayes"],
    "Random Forest": bundle["random_forest"],
    "KNN": bundle["knn"]
}

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Diabetes Prediction API is running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = [
            "num_preg", "glucose_conc", "diastolic_bp", "thickness",
            "insulin", "bmi", "diab_pred", "age"
        ]

        values = [float(data[key]) for key in features]

        if not np.all(np.isfinite(values)):
            return jsonify({"error": "Inputs must be finite numbers"}), 400

        input_data = np.array(values).reshape(1, -1)

        # Apply the same preprocessing used during training
        columns_to_check = [1, 2, 3, 4, 5]
        input_data[:, columns_to_check] = np.where(
            input_data[:, columns_to_check] == 0,
            np.nan,
            input_data[:, columns_to_check]
        )

        input_data = imputer.transform(input_data)
        input_data = scaler.transform(input_data)

        results = {}

        for model_name, model in models.items():
            prediction = int(model.predict(input_data)[0])

            results[model_name] = {
                "prediction": prediction,
                "result": (
                    "Diabetes predicted" if prediction == 1
                    else "No diabetes predicted"
                )
            }

        return jsonify({
            "success": True,
            "predictions": results
        })

    except (KeyError, TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Please provide all eight valid numerical inputs."
        }), 400

    except Exception:
        return jsonify({
            "success": False,
            "error": "Prediction failed. Check the server configuration."
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
