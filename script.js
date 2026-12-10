
const form = document.getElementById("predictionForm");
const results = document.getElementById("results");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    results.innerHTML = "Predicting...";

    const data = {
        num_preg: Number(document.getElementById("num_preg").value),
        glucose_conc: Number(document.getElementById("glucose_conc").value),
        diastolic_bp: Number(document.getElementById("diastolic_bp").value),
        thickness: Number(document.getElementById("thickness").value),
        insulin: Number(document.getElementById("insulin").value),
        bmi: Number(document.getElementById("bmi").value),
        diab_pred: Number(document.getElementById("diab_pred").value),
        age: Number(document.getElementById("age").value)
    };

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed");
        }

        results.innerHTML = "<h3>Prediction Results</h3>";

        for (const [model, prediction] of Object.entries(result.predictions)) {
            results.innerHTML += `
                <p>
                    ${model}: ${prediction.result}
                </p>
            `;
        }

    } catch (error) {
        results.textContent = "Error: " + error.message;
    }
});
