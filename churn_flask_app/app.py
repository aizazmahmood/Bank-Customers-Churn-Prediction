import os
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file

from services.predictor import ChurnPredictor, ModelNotReadyError


APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
UPLOADS_DIR = APP_DIR / "uploads"
RUNS_DIR = APP_DIR / "runs"

UPLOADS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

predictor = ChurnPredictor(artifacts_dir=str(ARTIFACTS_DIR))


def _load_model_once():
    if predictor.model is None:
        predictor.load()


def _parse_form(form) -> dict:
    return {
        "CreditScore": int(form.get("CreditScore", "")),
        "Geography": str(form.get("Geography", "")),
        "Gender": str(form.get("Gender", "")),
        "Age": int(form.get("Age", "")),
        "Tenure": int(form.get("Tenure", "")),
        "Balance": float(form.get("Balance", "")),
        "NumOfProducts": int(form.get("NumOfProducts", "")),
        "HasCrCard": int(form.get("HasCrCard", "")),
        "IsActiveMember": int(form.get("IsActiveMember", "")),
        "EstimatedSalary": float(form.get("EstimatedSalary", "")),
    }


def _json_safe(x: Any) -> Any:
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    return str(x)


@app.route("/", methods=["GET"])
def index():
    meta = None
    try:
        _load_model_once()
        meta = predictor.meta
    except Exception:
        meta = None
    return render_template("index.html", meta=meta)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        _load_model_once()
        payload = _parse_form(request.form)
        result = predictor.predict_one(payload)

        rid = uuid.uuid4().hex[:10]
        result["id"] = rid
        result["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        run_path = RUNS_DIR / f"{rid}.json"
        with run_path.open("w", encoding="utf-8") as f:
            json.dump(_json_safe(result), f, indent=2)

        return redirect(url_for("result", rid=rid))

    except ModelNotReadyError as e:
        return render_template("error.html", title="Artifacts missing", message=str(e)), 500
    except Exception as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))


@app.route("/result/<rid>", methods=["GET"])
def result(rid: str):
    run_path = RUNS_DIR / f"{rid}.json"
    if not run_path.exists():
        return render_template("error.html", title="Result not found", message="Invalid result id."), 404

    data = json.loads(run_path.read_text(encoding="utf-8"))

    data["probability"] = float(data.get("probability", 0.0))
    data["threshold"] = float(data.get("threshold", 0.5))
    data["prediction"] = int(data.get("prediction", 0))

    return render_template("result.html", r=data, meta=predictor.meta if predictor.meta else None)


@app.route("/model", methods=["GET"])
def model_info():
    try:
        _load_model_once()
        return render_template("model.html", meta=predictor.meta or {})
    except Exception as e:
        return render_template("error.html", title="Model info unavailable", message=str(e)), 500


@app.route("/batch", methods=["GET", "POST"])
def batch():
    try:
        _load_model_once()

        if request.method == "GET":
            return render_template("batch.html", meta=predictor.meta)

        f = request.files.get("file")
        if not f or f.filename.strip() == "":
            flash("Please upload a CSV file.", "danger")
            return redirect(url_for("batch"))

        df = pd.read_csv(f)
        out = predictor.predict_batch(df)

        out_name = f"batch_{uuid.uuid4().hex[:8]}.csv"
        out_path = UPLOADS_DIR / out_name
        out.to_csv(out_path, index=False)

        preview = out.head(25).to_dict(orient="records")
        return render_template("batch.html", meta=predictor.meta, table=preview, out_file=out_name)

    except Exception as e:
        flash(str(e), "danger")
        return redirect(url_for("batch"))


@app.route("/download/<filename>", methods=["GET"])
def download(filename: str):
    path = UPLOADS_DIR / filename
    if not path.exists():
        return render_template("error.html", title="File not found", message="Download file does not exist."), 404
    return send_file(path, as_attachment=True, download_name=filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        _load_model_once()
        payload = request.get_json(force=True)
        result = predictor.predict_one(payload)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", title="Page not found", message="The page does not exist."), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("error.html", title="Server error", message="Server error occurred."), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
