from src.customer_analyzer import get_customer_history as get_customer_history_from_db
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
from dotenv import load_dotenv
import shap
import pandas as pd
from pymongo import MongoClient
from datetime import datetime, timezone
import joblib
import json
import os
import uuid
import numpy as np

# ============================================================
# BASIC CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

load_dotenv(BASE_DIR / ".env")

MONGO_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "return_abuse")

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="E-Commerce Return & Refund Abuse Detection API",
    description="AI-based customer behavioral risk assessment system",
    version="1.0.0"
)

# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# MONGODB CONNECTION
# ============================================================

client = None
db = None

customers_collection = None
orders_collection = None
predictions_collection = None

if MONGO_URI:
    try:
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000
        )
        client.admin.command("ping")

        db = client[DB_NAME]

        customers_collection = db["customers"]
        orders_collection = db["orders"]
        predictions_collection = db["predictions"]

        print("APP DATABASE:", db.name)
        print("APP ORDERS COLLECTION:", orders_collection.full_name)
        print("MongoDB connected successfully")

    except Exception as e:
        print("MongoDB connection failed:", e)
else:
    print("MONGODB_URI not found in .env")

# ============================================================
# LOAD MACHINE LEARNING MODELS
# ============================================================

xgboost_model = None
isolation_forest = None

try:
    xgboost_model = joblib.load(
    MODELS_DIR / "xgboost_return_abuse_model.pkl"
)
    print("XGBoost model loaded successfully")

except Exception as e:
    print("Could not load XGBoost model:", e)

try:
    isolation_forest = joblib.load(
        MODELS_DIR / "isolation_forest_return_abuse.pkl"
    )
    print("Isolation Forest model loaded successfully")

except Exception as e:
    print("Could not load Isolation Forest model:", e)

# ============================================================
# LOAD FEATURE CONFIGURATION
# ============================================================

behavioral_features = {}

try:
    with open(
        MODELS_DIR / "behavioral_features.json",
        "r",
        encoding="utf-8"
    ) as f:
        behavioral_features = json.load(f)

    print("Behavioral feature configuration loaded")

except Exception as e:
    print("Could not load behavioral feature configuration:", e)

# ============================================================
# SHAP MODEL EXPLAINABILITY
# ============================================================

shap_explainer = None

if xgboost_model is not None:
    try:
        feature_names = [
            "total_orders_lifetime",
            "total_returns_lifetime",
            "return_rate_pct",
            "customer_support_contacts",
            "previous_dispute_count",
            "wishlist_to_cart_time_hrs",
            "refund_to_order_ratio",
            "returns_per_order",
            "disputes_per_order",
            "support_contacts_per_order"
        ]

        raw_data = pd.read_csv(
            BASE_DIR / "data" / "ecommerce_return_abuse_dataset.csv",
            nrows=100
        )

        raw_data["refund_to_order_ratio"] = (
            raw_data["refund_amount_requested_usd"]
            / raw_data["avg_order_value_usd"].replace(0, 1)
        )

        raw_data["returns_per_order"] = (
            raw_data["total_returns_lifetime"]
            / raw_data["total_orders_lifetime"].replace(0, 1)
        )

        raw_data["disputes_per_order"] = (
            raw_data["previous_dispute_count"]
            / raw_data["total_orders_lifetime"].replace(0, 1)
        )

        raw_data["support_contacts_per_order"] = (
            raw_data["customer_support_contacts"]
            / raw_data["total_orders_lifetime"].replace(0, 1)
        )

        background = raw_data[feature_names].fillna(0)

        shap_explainer = shap.Explainer(
            xgboost_model.predict_proba,
            background
        )

        print("SHAP explainer initialized successfully")

    except Exception as e:
        print("Could not initialize SHAP explainer:", e)

# ============================================================
# MONGODB SAFE CONVERTER
# ============================================================

def make_mongo_safe(value):

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return [
            make_mongo_safe(item)
            for item in value.tolist()
        ]

    if isinstance(value, dict):
        return {
            key: make_mongo_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_mongo_safe(item)
            for item in value
        ]

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    return value

# ============================================================
# PYDANTIC MODELS
# ============================================================

class AbusePredictionRequest(BaseModel):

    total_orders_lifetime: int = Field(..., ge=0)
    total_returns_lifetime: int = Field(..., ge=0)
    return_rate_pct: float = Field(..., ge=0)

    customer_support_contacts: int = Field(..., ge=0)
    previous_dispute_count: int = Field(..., ge=0)

    wishlist_to_cart_time_hrs: float = Field(..., ge=0)

    refund_to_order_ratio: float = Field(..., ge=0)
    returns_per_order: float = Field(..., ge=0)
    disputes_per_order: float = Field(..., ge=0)
    support_contacts_per_order: float = Field(..., ge=0)


class StoreOrderRequest(BaseModel):

    customer_id: str
    product_name: str
    amount: float = Field(..., ge=0)


class CustomerAnalysisRequest(BaseModel):

    customer_id: str

# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "E-Commerce Return & Refund Abuse Detection API",
        "status": "running"
    }

# ============================================================
# BEHAVIORAL RISK ASSESSMENT
# ============================================================

def calculate_behavioral_risk(features):

    score = 0
    risk_factors = []

    if features["customer_support_contacts"] >= 6:
        score += 30
        risk_factors.append(
            "Very high customer support contacts"
        )

    elif features["customer_support_contacts"] >= 3:
        score += 15
        risk_factors.append(
            "Elevated customer support contacts"
        )

    if features["previous_dispute_count"] >= 3:
        score += 30
        risk_factors.append(
            "Multiple previous disputes"
        )

    elif features["previous_dispute_count"] >= 1:
        score += 15
        risk_factors.append(
            "Previous customer disputes"
        )

    if features["support_contacts_per_order"] >= 0.20:
        score += 25
        risk_factors.append(
            "Very high support contacts per order"
        )

    elif features["support_contacts_per_order"] >= 0.10:
        score += 15
        risk_factors.append(
            "Elevated support contacts per order"
        )

    if features["refund_to_order_ratio"] >= 0.99:
        score += 15
        risk_factors.append(
            "Very high refund-to-order ratio"
        )

    elif features["refund_to_order_ratio"] >= 0.25:
        score += 10
        risk_factors.append(
            "Elevated refund-to-order ratio"
        )

    score = min(score, 100)

    if score < 30:
        level = "LOW"

    elif score < 60:
        level = "MEDIUM"

    else:
        level = "HIGH"

    return {
        "behavioral_risk_score": score,
        "behavioral_risk_level": level,
        "risk_factors": risk_factors
    }
    # ============================================================
# CREATE MODEL INPUT
# ============================================================

def create_model_input(request):

    features = {

        "total_orders_lifetime": float(
            request.total_orders_lifetime
        ),

        "total_returns_lifetime": float(
            request.total_returns_lifetime
        ),

        "return_rate_pct": float(
            request.return_rate_pct
        ),

        "customer_support_contacts": float(
            request.customer_support_contacts
        ),

        "previous_dispute_count": float(
            request.previous_dispute_count
        ),

        "wishlist_to_cart_time_hrs": float(
            request.wishlist_to_cart_time_hrs
        ),

        "refund_to_order_ratio": float(
            request.refund_to_order_ratio
        ),

        "returns_per_order": float(
            request.returns_per_order
        ),

        "disputes_per_order": float(
            request.disputes_per_order
        ),

        "support_contacts_per_order": float(
            request.support_contacts_per_order
        )
    }

    return features


# ============================================================
# FALLBACK RISK CALCULATION
# ============================================================

def fallback_risk_score(features):

    score = 0.0

    if features["return_rate_pct"] >= 60:
        score += 30

    elif features["return_rate_pct"] >= 40:
        score += 20

    elif features["return_rate_pct"] >= 25:
        score += 10

    if features["previous_dispute_count"] >= 4:
        score += 20

    elif features["previous_dispute_count"] >= 2:
        score += 10

    if features["customer_support_contacts"] >= 6:
        score += 15

    elif features["customer_support_contacts"] >= 4:
        score += 8

    if features["returns_per_order"] >= 0.6:
        score += 20

    elif features["returns_per_order"] >= 0.4:
        score += 10

    if features["disputes_per_order"] >= 0.15:
        score += 10

    if features["refund_to_order_ratio"] >= 0.9:
        score += 5

    score = min(score, 100)

    return score / 100


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict_abuse(
    request: AbusePredictionRequest,
    save_prediction: bool = True
):

    features = create_model_input(request)

    probability = None

    # --------------------------------------------------------
    # XGBOOST MODEL
    # --------------------------------------------------------

    if xgboost_model is not None:

        try:

            feature_names = list(features.keys())

            model_input = pd.DataFrame(
                [features],
                columns=feature_names
            )

            if hasattr(xgboost_model, "predict_proba"):

                probabilities = (
                    xgboost_model.predict_proba(
                        model_input
                    )[0]
                )

                classes = list(
                    xgboost_model.classes_
                )

                # Find probability corresponding to abuse class 1
                if 1 in classes:

                    abuse_index = classes.index(1)

                    probability = float(
                        probabilities[abuse_index]
                    )

                else:

                    raise ValueError(
                        "Abuse class 1 not found in model classes"
                    )

            else:

                prediction_value = (
                    xgboost_model.predict(
                        model_input
                    )[0]
                )

                probability = float(
                    prediction_value
                )

            print("MODEL CLASSES:", xgboost_model.classes_)
            print("MODEL PROBABILITY:", probability)

        except Exception as e:

            print(
                "XGBoost processing warning:",
                e
            )

            probability = None

    # --------------------------------------------------------
    # FALLBACK
    # --------------------------------------------------------

    if probability is None:

        probability = fallback_risk_score(
            features
        )

    probability = max(
        0.0,
        min(1.0, float(probability))
    )

    risk_score = round(
        probability * 100,
        4
    )

    # --------------------------------------------------------
    # BEHAVIORAL RISK
    # --------------------------------------------------------

    behavioral_risk = calculate_behavioral_risk(
        features
    )

    # --------------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------------

    if risk_score >= 70:

        risk_level = "HIGH"
        prediction = "Potential Return/Refund Abuse"

    elif risk_score >= 40:

        risk_level = "MEDIUM"
        prediction = "Needs Further Review"

    else:

        risk_level = "LOW"
        prediction = "Likely Legitimate"

    # --------------------------------------------------------
    # ISOLATION FOREST
    # --------------------------------------------------------

    anomaly_detected = False
    anomaly_score = 0.0

    if isolation_forest is not None:

        try:

            anomaly_input = pd.DataFrame(
                [features],
                columns=list(features.keys())
            )

            anomaly_prediction = (
                isolation_forest.predict(
                    anomaly_input
                )[0]
            )

            anomaly_detected = bool(
                anomaly_prediction == -1
            )

            raw_score = float(
                isolation_forest.decision_function(
                    anomaly_input
                )[0]
            )

            anomaly_score = round(
                max(
                    0,
                    min(
                        100,
                        50 - (raw_score * 100)
                    )
                ),
                2
            )

        except Exception as e:

            print(
                "Isolation Forest processing warning:",
                e
            )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    result = {

        "prediction": prediction,

        "abuse_probability": round(
            probability,
            4
        ),

        "risk_score": risk_score,

        "risk_level": risk_level,

        "behavioral_risk_score":
            behavioral_risk["behavioral_risk_score"],

        "behavioral_risk_level":
            behavioral_risk["behavioral_risk_level"],

        "risk_factors":
            behavioral_risk["risk_factors"],

        "anomaly_detected":
            anomaly_detected,

        "anomaly_score":
            anomaly_score,

        "model_details": {

            "supervised_model": "XGBoost",

            "anomaly_model": "Isolation Forest"
        },

        "risk_score_explanation": (
            "Risk score is derived from XGBoost probability; "
            "behavioral risk score is a separate experimental "
            "rule-based index."
        )
    }

    # --------------------------------------------------------
    # SAVE STANDALONE PREDICTION
    # --------------------------------------------------------

    if (
        save_prediction
        and predictions_collection is not None
    ):

        try:

            prediction_record = {

                **features,

                **result,

                "type": "standalone_prediction",

                "created_at": datetime.now(
                    timezone.utc
                )
            }

            predictions_collection.insert_one(
                make_mongo_safe(
                    prediction_record
                )
            )

        except Exception as e:

            print(
                "Prediction MongoDB storage warning:",
                e
            )

    return result


# ============================================================
# STORE ORDER
# ============================================================

@app.post("/store/order")
def create_store_order(
    request: StoreOrderRequest
):

    if orders_collection is None:

        raise HTTPException(
            status_code=500,
            detail="MongoDB is not connected"
        )

    order_id = (
        "ORD-"
        + uuid.uuid4().hex[:8].upper()
    )

    order = {

        "customer_id": request.customer_id,

        "order_id": order_id,

        "product_name": request.product_name,

        "amount": float(request.amount),

        "order_date": datetime.now(
            timezone.utc
        ),

        "returned": False,

        "refund_amount": 0.0,

        "demo_customer": True
    }

    order = make_mongo_safe(order)

    orders_collection.insert_one(order)

    return {

        "success": True,

        "message": "Order placed successfully",

        "order_id": order_id,

        "customer_id": request.customer_id,

        "product_name": request.product_name,

        "amount": request.amount
    }


# ============================================================
# GET CUSTOMER HISTORY
# ============================================================

def get_customer_history(customer_id: str):

    if (
        customers_collection is None
        or orders_collection is None
    ):
        return None

    customer = None

    try:

        customer = customers_collection.find_one(
            {
                "customer_id": customer_id
            }
        )

    except Exception as e:

        print("Customer lookup warning:", e)

    if customer is not None:

        total_orders = int(
            customer.get(
                "orders",
                customer.get(
                    "total_orders_lifetime",
                    0
                )
            )
        )

        total_returns = int(
            customer.get(
                "returns",
                customer.get(
                    "total_returns_lifetime",
                    0
                )
            )
        )

        total_refund_amount = float(
            customer.get(
                "refund_amount",
                customer.get(
                    "total_refund_amount",
                    0
                )
            )
        )

        total_order_value = float(
            customer.get(
                "order_value",
                customer.get(
                    "total_order_value",
                    0
                )
            )
        )

        support_contacts = int(
            customer.get(
                "support_contacts",
                customer.get(
                    "customer_support_contacts",
                    0
                )
            )
        )

        dispute_count = int(
            customer.get(
                "disputes",
                customer.get(
                    "previous_dispute_count",
                    0
                )
            )
        )

        wishlist_time = float(
            customer.get(
                "wishlist_time",
                customer.get(
                    "wishlist_to_cart_time_hrs",
                    48
                )
            )
        )

        return {

            "customer_id": customer_id,

            "total_orders_lifetime": total_orders,

            "total_returns_lifetime": total_returns,

            "total_refund_amount": total_refund_amount,

            "total_order_value": total_order_value,

            "customer_support_contacts": support_contacts,

            "previous_dispute_count": dispute_count,

            "wishlist_to_cart_time_hrs": wishlist_time
        }

    # Fallback to order collection

    orders = list(
        orders_collection.find(
            {
                "customer_id": customer_id
            }
        )
    )

    if not orders:
        return None

    total_orders = len(orders)

    total_returns = sum(
        1
        for order in orders
        if bool(order.get("returned", False))
    )

    total_refund_amount = sum(
        float(
            order.get("refund_amount", 0)
        )
        for order in orders
    )

    total_order_value = sum(
        float(
            order.get(
                "amount",
                order.get("order_value", 0)
            )
        )
        for order in orders
    )

    return {

        "customer_id": customer_id,

        "total_orders_lifetime": total_orders,

        "total_returns_lifetime": total_returns,

        "total_refund_amount": total_refund_amount,

        "total_order_value": total_order_value,

        "customer_support_contacts": 0,

        "previous_dispute_count": 0,

        "wishlist_to_cart_time_hrs": 48
    }
    # ============================================================
# CUSTOMER ANALYSIS
# ============================================================

@app.post("/analyze-customer")
def analyze_customer(request: CustomerAnalysisRequest):

    customer_id = request.customer_id

    # Fetch customer data from MongoDB
    history = get_customer_history_from_db(customer_id)

    if history is None:
        raise HTTPException(
            status_code=404,
            detail="Customer not found"
        )

    total_orders = max(
        float(history.get("total_orders_lifetime", 0)),
        1
    )

    total_returns = float(
        history.get("total_returns_lifetime", 0)
    )

    total_refund_amount = float(
        history.get("total_refund_amount", 0)
    )

    total_order_value = max(
        float(history.get("total_order_value", 0)),
        1
    )

    return_rate = (total_returns / total_orders) * 100
    returns_per_order = total_returns / total_orders

    disputes = float(
        history.get("previous_dispute_count", 0)
    )

    support_contacts = float(
        history.get("customer_support_contacts", 0)
    )

    disputes_per_order = disputes / total_orders
    support_per_order = support_contacts / total_orders

    refund_to_order_ratio = (
        total_refund_amount / total_order_value
    )

    prediction_request = AbusePredictionRequest(
        total_orders_lifetime=total_orders,
        total_returns_lifetime=total_returns,
        return_rate_pct=return_rate,
        customer_support_contacts=support_contacts,
        previous_dispute_count=disputes,
        wishlist_to_cart_time_hrs=float(
            history.get("wishlist_to_cart_time_hrs", 48)
        ),
        refund_to_order_ratio=refund_to_order_ratio,
        returns_per_order=returns_per_order,
        disputes_per_order=disputes_per_order,
        support_contacts_per_order=support_per_order
    )

    # Do not save a separate prediction record here.
    # The customer analysis record below is the single record saved.
    prediction = predict_abuse(
        prediction_request,
        save_prediction=False
    )

    # Add calculated values to customer history
    history["return_rate_pct"] = round(return_rate, 2)
    history["refund_to_order_ratio"] = round(
        refund_to_order_ratio, 4
    )
    history["returns_per_order"] = round(
        returns_per_order, 4
    )
    history["disputes_per_order"] = round(
        disputes_per_order, 4
    )
    history["support_contacts_per_order"] = round(
        support_per_order, 4
    )

    result = {
        "customer_id": customer_id,
        "customer_history": history,
        "analysis": prediction
    }

    # Save one customer analysis record
    if predictions_collection is not None:
        try:
            analysis_record = {
                "customer_id": customer_id,
                "type": "customer_analysis",
                "risk_level": prediction.get("risk_level"),
                "risk_score": prediction.get("risk_score"),
                "prediction": prediction.get("prediction"),
                "abuse_probability": prediction.get(
                    "abuse_probability"
                ),
                "behavioral_risk_score": prediction.get(
                    "behavioral_risk_score"
                ),
                "behavioral_risk_level": prediction.get(
                    "behavioral_risk_level"
                ),
                "anomaly_detected": prediction.get(
                    "anomaly_detected"
                ),
                "anomaly_score": prediction.get(
                    "anomaly_score"
                ),
                "result": result,
                "created_at": datetime.now(timezone.utc)
            }

            predictions_collection.insert_one(
                make_mongo_safe(analysis_record)
            )

        except Exception as e:
            print("Customer analysis storage warning:", e)

    return result


# ============================================================
# GET CUSTOMER HISTORY API
# ============================================================

@app.get("/customer/{customer_id}")
def customer_history(customer_id: str):

    history = get_customer_history(customer_id)

    if history is None:
        raise HTTPException(
            status_code=404,
            detail="Customer not found"
        )

    return make_mongo_safe(history)


# ============================================================
# DASHBOARD STATISTICS
# ============================================================

@app.get("/dashboard/stats")
def dashboard_stats():

    empty_stats = {
        "customers_analyzed": 0,
        "high_risk": 0,
        "medium_risk": 0,
        "low_risk": 0
    }

    if predictions_collection is None:
        return empty_stats

    try:
        records = list(
            predictions_collection.find(
                {"type": "customer_analysis"}
            ).sort("created_at", -1)
        )

        # Keep only the latest analysis for each customer
        latest_records = {}

        for record in records:
            customer_id = record.get("customer_id")

            if customer_id and customer_id not in latest_records:
                latest_records[customer_id] = record

        high = 0
        medium = 0
        low = 0

        for record in latest_records.values():

            risk_level = record.get("risk_level")

            if not risk_level:
                analysis = (
                    record.get("result", {}).get("analysis", {})
                )
                risk_level = analysis.get("risk_level")

            if risk_level == "HIGH":
                high += 1
            elif risk_level == "MEDIUM":
                medium += 1
            elif risk_level == "LOW":
                low += 1

        return {
            "customers_analyzed": len(latest_records),
            "high_risk": high,
            "medium_risk": medium,
            "low_risk": low
        }

    except Exception as e:
        print("Dashboard statistics error:", e)
        return empty_stats


# ============================================================
# RECENT CUSTOMER PREDICTIONS
# ============================================================

@app.get("/dashboard/recent")
def recent_predictions():

    if predictions_collection is None:
        return []

    try:
        records = list(
            predictions_collection.find(
                {"type": "customer_analysis"}
            ).sort(
                "created_at",
                -1
            ).limit(50)
        )

        latest_records = {}

        for record in records:
            customer_id = record.get("customer_id")

            if not customer_id:
                continue

            # Keep only the latest record for each customer
            if customer_id not in latest_records:
                latest_records[customer_id] = record

        recent = list(latest_records.values())[:10]

        for record in recent:

            analysis = (
                record.get("result", {}).get("analysis", {})
            )

            # Use top-level values, with nested values as fallback
            record["risk_level"] = (
                record.get("risk_level")
                or analysis.get("risk_level")
            )

            record["risk_score"] = (
                record.get("risk_score")
                if record.get("risk_score") is not None
                else analysis.get("risk_score")
            )

            record["prediction"] = (
                record.get("prediction")
                if record.get("prediction") is not None
                else analysis.get("prediction")
            )

            record["abuse_probability"] = (
                record.get("abuse_probability")
                if record.get("abuse_probability") is not None
                else analysis.get("abuse_probability")
            )

            record["behavioral_risk_score"] = (
                record.get("behavioral_risk_score")
                if record.get("behavioral_risk_score") is not None
                else analysis.get("behavioral_risk_score")
            )

            record["behavioral_risk_level"] = (
                record.get("behavioral_risk_level")
                or analysis.get("behavioral_risk_level")
            )

            record["anomaly_detected"] = (
                record.get("anomaly_detected")
                if record.get("anomaly_detected") is not None
                else analysis.get("anomaly_detected")
            )

            record["anomaly_score"] = (
                record.get("anomaly_score")
                if record.get("anomaly_score") is not None
                else analysis.get("anomaly_score")
            )

            record.pop("_id", None)

        return make_mongo_safe(recent)

    except Exception as e:
        print("Recent prediction error:", e)
        return []


# ============================================================
# STARTUP MESSAGE
# ============================================================

@app.on_event("startup")
def startup_event():

    print()
    print("=" * 60)
    print("E-Commerce Return & Refund Abuse Detection API")
    print("=" * 60)

    if client is not None:
        print("MongoDB: CONNECTED")
    else:
        print("MongoDB: NOT CONNECTED")

    if xgboost_model is not None:
        print("XGBoost: LOADED")
    else:
        print("XGBoost: NOT LOADED")

    if isolation_forest is not None:
        print("Isolation Forest: LOADED")
    else:
        print("Isolation Forest: NOT LOADED")

    print("=" * 60)


# ============================================================
# SHAP EXPLANATION ENDPOINT
# ============================================================

@app.post("/explain")
def explain_prediction(request: AbusePredictionRequest):

    if shap_explainer is None:
        raise HTTPException(
            status_code=503,
            detail="SHAP explainer is not available"
        )

    features = create_model_input(request)

    feature_names = [
        "total_orders_lifetime",
        "total_returns_lifetime",
        "return_rate_pct",
        "customer_support_contacts",
        "previous_dispute_count",
        "wishlist_to_cart_time_hrs",
        "refund_to_order_ratio",
        "returns_per_order",
        "disputes_per_order",
        "support_contacts_per_order"
    ]

    input_df = pd.DataFrame(
        [features],
        columns=feature_names
    )

    try:
        explanation = shap_explainer(input_df)
        values = np.asarray(explanation.values)

        if values.ndim == 3:
            values = values[0, :, 1]
        elif values.ndim == 2:
            values = values[0]

        contributions = {
            name: round(float(value), 6)
            for name, value in zip(feature_names, values)
        }

        ranked = sorted(
            contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        return {
            "explanation_method": "SHAP",
            "note": (
                "SHAP contributions explain the model output; "
                "they do not establish that a customer committed abuse."
            ),
            "feature_contributions": contributions,
            "top_contributing_features": [
                {
                    "feature": name,
                    "contribution": value
                }
                for name, value in ranked[:5]
            ]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation failed: {str(e)}"
        )