import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "knn_model.pkl", "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step (ranges match the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 500, 5000, "1"),
    ("Num_Bedrooms", "Bedrooms", 1, 5, "1"),
    ("Num_Bathrooms", "Bathrooms", 1, 3, "1"),
    ("Year_Built", "Year built", 1950, 2022, "1"),
    ("Lot_Size", "Lot size", 0.5, 5, "any"),
    ("Garage_Size", "Garage size (cars)", 0, 2, "1"),
    ("Neighborhood_Quality", "Neighborhood quality (1 to 10)", 1, 10, "1"),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House price estimator</title>
  <style>
* { box-sizing: border-box; }
body { margin: 0; padding: 32px 16px; background: #e6edf2; color: #162c3d;
       font-family: "Segoe UI", system-ui, sans-serif; line-height: 1.5; }
main { max-width: 640px; margin: auto; background: #fff; padding: 32px;
       border-top: 8px solid #1d5c7a; }
h1 { margin: 0; font-family: Georgia, serif; }
form { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
label { display: flex; flex-direction: column; justify-content: end; gap: 4px; font-weight: 600; }
input { width: 100%; padding: 10px; font: inherit; border: 1px solid #8aa0b0; border-radius: 4px; }
button { grid-column: 1 / -1; padding: 13px; font: inherit; font-weight: 600; color: #fff;
         background: #1d5c7a; border: 0; border-radius: 4px; cursor: pointer; }
button:hover { background: #134459; }
input:focus-visible, button:focus-visible { outline: 3px solid #e0a526; outline-offset: 2px; }
.result { margin-top: 24px; padding: 20px; background: #162c3d; color: #fff; }
.result strong { display: block; font: 2.5rem Georgia, serif; }
.error { color: #a12622; font-weight: 600; }
@media (max-width: 520px) { form { grid-template-columns: 1fr; } main { padding: 20px; } }
  </style>
</head>
<body>
  <main>
    <h1>House price estimator</h1>
    <p>Enter the property details to get an estimated price.</p>

    <form method="post">
      {% for name, label, low, high, step in fields %}
      <label>
        {{ label }}
        <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}"
               step="{{ step }}" value="{{ form.get(name, '') }}"
               placeholder="{{ low }} to {{ high }}" required>
      </label>
      {% endfor %}
      <button type="submit">Estimate price</button>
    </form>

    {% if prediction %}
    <section class="result" aria-live="polite">
      Estimated price
      <strong>{{ prediction }}</strong>
    </section>
    {% endif %}
    {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction, error = None, None

    if request.method == "POST":
        try:
            values = {}
            for name, label, low, high, step in FIELDS:
                value = float(request.form.get(name, ""))
                if not low <= value <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                if step == "1" and not value.is_integer():
                    raise ValueError(f"{label} must be a whole number.")
                values[name] = value

            data = pd.DataFrame([values], columns=model.feature_names_in_)
            prediction = f"{model.predict(data)[0]:,.0f}"
        except ValueError as e:
            message = str(e)
            error = ("Fill in every field with a number."
                     if "could not convert" in message else message)

    return render_template_string(PAGE, fields=FIELDS, form=request.form,
                           prediction=prediction, error=error)


if __name__ == "__main__":
    app.run(debug=True)
