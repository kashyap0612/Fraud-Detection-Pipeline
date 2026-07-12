import sys
import time
import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List

# Append the directory of this file to sys.path so pickled modules can be found
sys.path.append(os.path.abspath(os.path.dirname(__file__)))


# Initialize FastAPI App
app = FastAPI(
    title="Real-Time Fraud Detection Inference Service",
    description="FastAPI service for predicting credit card transaction fraud using XGBoost model.",
    version="1.0.0"
)

# Global variables for model artifacts
artifacts = None
feature_engineer = None
preprocessor = None
model = None
threshold = 0.5

@app.on_event("startup")
def load_model():
    global artifacts, feature_engineer, preprocessor, model, threshold
    model_path = "models/fraud_detection_model.joblib"
    if not os.path.exists(model_path):
        print(f"WARNING: Model file '{model_path}' not found! Start server with caution.")
        return
        
    print(f"Loading trained model artifacts from {model_path}...")
    artifacts = joblib.load(model_path)
    feature_engineer = artifacts['feature_engineer']
    preprocessor = artifacts['preprocessor']
    model = artifacts['model']
    threshold = artifacts['threshold']
    print(f"Model successfully loaded. Classification Threshold: {threshold:.4f}")

# Define Pydantic Schema for incoming transactions
class Transaction(BaseModel):
    TransactionID: Optional[int] = Field(default=9999999, description="Unique transaction ID")
    TransactionDT: Optional[int] = Field(default=86400, description="Time in seconds from reference point")
    TransactionAmt: float = Field(..., description="Transaction amount in currency units")
    ProductCD: Optional[str] = Field(default="W", description="Product code (e.g. W, H, C, S, R)")
    card1: int = Field(..., description="Payment card 1 (Issue bank code)")
    card2: Optional[float] = Field(default=None)
    card3: Optional[float] = Field(default=None)
    card4: Optional[str] = Field(default=None, description="Card brand (e.g. visa, mastercard)")
    card5: Optional[float] = Field(default=None)
    card6: Optional[str] = Field(default=None, description="Card type (e.g. credit, debit)")
    addr1: Optional[float] = Field(default=None, description="Billing region code")
    addr2: Optional[float] = Field(default=None, description="Billing country code")
    dist1: Optional[float] = Field(default=None, description="Distance 1")
    dist2: Optional[float] = Field(default=None, description="Distance 2")
    P_emaildomain: Optional[str] = Field(default=None)
    R_emaildomain: Optional[str] = Field(default=None)
    
    # Counts C1-C14
    C1: Optional[float] = 1.0
    C2: Optional[float] = 1.0
    C3: Optional[float] = 0.0
    C4: Optional[float] = 0.0
    C5: Optional[float] = 0.0
    C6: Optional[float] = 1.0
    C7: Optional[float] = 0.0
    C8: Optional[float] = 0.0
    C9: Optional[float] = 1.0
    C10: Optional[float] = 0.0
    C11: Optional[float] = 1.0
    C12: Optional[float] = 1.0
    C13: Optional[float] = 1.0
    C14: Optional[float] = 1.0
    
    # Timedeltas D1-D15
    D1: Optional[float] = 0.0
    D2: Optional[float] = 0.0
    D3: Optional[float] = 0.0
    D4: Optional[float] = 0.0
    D5: Optional[float] = 0.0
    D6: Optional[float] = 0.0
    D7: Optional[float] = 0.0
    D8: Optional[float] = 0.0
    D9: Optional[float] = 0.0
    D10: Optional[float] = 0.0
    D11: Optional[float] = 0.0
    D12: Optional[float] = 0.0
    D13: Optional[float] = 0.0
    D14: Optional[float] = 0.0
    D15: Optional[float] = 0.0
    
    # Matchings M1-M9
    M1: Optional[str] = None
    M2: Optional[str] = None
    M3: Optional[str] = None
    M4: Optional[str] = None
    M5: Optional[str] = None
    M6: Optional[str] = None
    M7: Optional[str] = None
    M8: Optional[str] = None
    M9: Optional[str] = None
    
    # Selected Vesta V-features
    V1: Optional[float] = 0.0
    V3: Optional[float] = 0.0
    V4: Optional[float] = 0.0
    V10: Optional[float] = 0.0
    V11: Optional[float] = 0.0
    V12: Optional[float] = 0.0
    V13: Optional[float] = 0.0
    V14: Optional[float] = 0.0
    V15: Optional[float] = 0.0
    V16: Optional[float] = 0.0
    V17: Optional[float] = 0.0
    V18: Optional[float] = 0.0
    V19: Optional[float] = 0.0
    V20: Optional[float] = 0.0
    V21: Optional[float] = 0.0
    V22: Optional[float] = 0.0
    V23: Optional[float] = 0.0
    V24: Optional[float] = 0.0
    V25: Optional[float] = 0.0
    V26: Optional[float] = 0.0
    V27: Optional[float] = 0.0
    V28: Optional[float] = 0.0
    V29: Optional[float] = 0.0
    V30: Optional[float] = 0.0
    V34: Optional[float] = 0.0
    V35: Optional[float] = 0.0
    V36: Optional[float] = 0.0
    V37: Optional[float] = 0.0
    V38: Optional[float] = 0.0
    V40: Optional[float] = 0.0
    V44: Optional[float] = 0.0
    V45: Optional[float] = 0.0
    V47: Optional[float] = 0.0
    V48: Optional[float] = 0.0
    V49: Optional[float] = 0.0
    V52: Optional[float] = 0.0
    V53: Optional[float] = 0.0
    V54: Optional[float] = 0.0
    V55: Optional[float] = 0.0
    V56: Optional[float] = 0.0
    V58: Optional[float] = 0.0
    V59: Optional[float] = 0.0
    V61: Optional[float] = 0.0
    V62: Optional[float] = 0.0
    V66: Optional[float] = 0.0
    V67: Optional[float] = 0.0
    V70: Optional[float] = 0.0
    V74: Optional[float] = 0.0
    V75: Optional[float] = 0.0
    V76: Optional[float] = 0.0
    V77: Optional[float] = 0.0
    V78: Optional[float] = 0.0
    V82: Optional[float] = 0.0
    V83: Optional[float] = 0.0
    V86: Optional[float] = 0.0
    V87: Optional[float] = 0.0
    V90: Optional[float] = 0.0
    V91: Optional[float] = 0.0
    V94: Optional[float] = 0.0
    V95: Optional[float] = 0.0
    V96: Optional[float] = 0.0
    V99: Optional[float] = 0.0
    V100: Optional[float] = 0.0
    V126: Optional[float] = 0.0
    V127: Optional[float] = 0.0
    V128: Optional[float] = 0.0
    V130: Optional[float] = 0.0
    V131: Optional[float] = 0.0
    V139: Optional[float] = 0.0
    V140: Optional[float] = 0.0
    V143: Optional[float] = 0.0
    V145: Optional[float] = 0.0
    V146: Optional[float] = 0.0
    V147: Optional[float] = 0.0
    V156: Optional[float] = 0.0
    V160: Optional[float] = 0.0
    V165: Optional[float] = 0.0
    V166: Optional[float] = 0.0
    V167: Optional[float] = 0.0
    V168: Optional[float] = 0.0
    V172: Optional[float] = 0.0
    V177: Optional[float] = 0.0
    V178: Optional[float] = 0.0
    V195: Optional[float] = 0.0
    V203: Optional[float] = 0.0
    V207: Optional[float] = 0.0
    V217: Optional[float] = 0.0
    V219: Optional[float] = 0.0
    V220: Optional[float] = 0.0
    V223: Optional[float] = 0.0
    V224: Optional[float] = 0.0
    V225: Optional[float] = 0.0
    V226: Optional[float] = 0.0
    V229: Optional[float] = 0.0
    V234: Optional[float] = 0.0
    V238: Optional[float] = 0.0
    V243: Optional[float] = 0.0
    V245: Optional[float] = 0.0
    V250: Optional[float] = 0.0
    V258: Optional[float] = 0.0
    V260: Optional[float] = 0.0
    V261: Optional[float] = 0.0
    V262: Optional[float] = 0.0
    V263: Optional[float] = 0.0
    V264: Optional[float] = 0.0
    V265: Optional[float] = 0.0
    V266: Optional[float] = 0.0
    V267: Optional[float] = 0.0
    V268: Optional[float] = 0.0
    V270: Optional[float] = 0.0
    V271: Optional[float] = 0.0
    V273: Optional[float] = 0.0
    V274: Optional[float] = 0.0
    V277: Optional[float] = 0.0
    V278: Optional[float] = 0.0
    V279: Optional[float] = 0.0
    V280: Optional[float] = 0.0
    V281: Optional[float] = 0.0
    V282: Optional[float] = 0.0
    V283: Optional[float] = 0.0
    V293: Optional[float] = 0.0
    V294: Optional[float] = 0.0
    V295: Optional[float] = 0.0
    V307: Optional[float] = 0.0
    V308: Optional[float] = 0.0
    V310: Optional[float] = 0.0
    V312: Optional[float] = 0.0
    V313: Optional[float] = 0.0
    V314: Optional[float] = 0.0
    V315: Optional[float] = 0.0
    V317: Optional[float] = 0.0
    V322: Optional[float] = 0.0
    V323: Optional[float] = 0.0
    V324: Optional[float] = 0.0
    V331: Optional[float] = 0.0
    V332: Optional[float] = 0.0
    V333: Optional[float] = 0.0
    V335: Optional[float] = 0.0
    V336: Optional[float] = 0.0
    V338: Optional[float] = 0.0
    
    # Identity Features (id_01 to id_38)
    id_01: Optional[float] = None
    id_02: Optional[float] = None
    id_03: Optional[float] = None
    id_04: Optional[float] = None
    id_05: Optional[float] = None
    id_06: Optional[float] = None
    id_09: Optional[float] = None
    id_10: Optional[float] = None
    id_11: Optional[float] = None
    id_12: Optional[str] = None
    id_13: Optional[float] = None
    id_14: Optional[float] = None
    id_15: Optional[str] = None
    id_16: Optional[str] = None
    id_17: Optional[float] = None
    id_19: Optional[float] = None
    id_20: Optional[float] = None
    id_30: Optional[str] = None
    id_31: Optional[str] = None
    id_32: Optional[float] = None
    id_33: Optional[str] = None
    id_35: Optional[str] = None
    id_36: Optional[str] = None
    id_37: Optional[str] = None
    id_38: Optional[str] = None
    DeviceType: Optional[str] = Field(default=None, description="Device classification (e.g. mobile, desktop)")
    DeviceInfo: Optional[str] = Field(default=None, description="Browser/device information string")

class BatchTransactions(BaseModel):
    transactions: List[Transaction]

@app.get("/health")
def health_check():
    """
    Health check endpoint to check API and Model status.
    """
    is_ready = (model is not None and preprocessor is not None and feature_engineer is not None)
    return {
        "status": "healthy" if is_ready else "degraded",
        "model_loaded": is_ready,
        "classification_threshold": threshold if is_ready else None
    }

@app.post("/predict")
def predict_fraud(transaction: Transaction):
    """
    Performs real-time fraud prediction for a single transaction.
    Processes request in under 300 ms.
    """
    if model is None or preprocessor is None or feature_engineer is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is not loaded yet or failed to initialize."
        )
        
    start_time = time.time()
    
    try:
        # 1. Convert incoming Pydantic class to dict
        tx_dict = transaction.model_dump()
        df = pd.DataFrame([tx_dict])
        
        # 2. Run feature engineering
        df_fe = feature_engineer.transform(df)
        
        # 3. Transform features
        df_processed = preprocessor.transform(df_fe)
        
        # 4. Predict probability
        prob = float(model.predict_proba(df_processed)[0, 1])
        
        # 5. Classify based on optimal threshold
        is_fraud = bool(prob >= threshold)
        
        # 6. Calculate prediction latency
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            "transaction_id": transaction.TransactionID,
            "is_fraud": is_fraud,
            "fraud_probability": round(prob, 4),
            "prediction_latency_ms": round(latency_ms, 2)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/predict/batch")
def predict_fraud_batch(batch: BatchTransactions):
    """
    Performs batch predictions for multiple transactions.
    """
    if model is None or preprocessor is None or feature_engineer is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is not loaded."
        )
        
    start_time = time.time()
    
    try:
        # Convert all to DataFrame
        records = [tx.model_dump() for tx in batch.transactions]
        df = pd.DataFrame(records)
        
        # Transform and predict
        df_fe = feature_engineer.transform(df)
        df_processed = preprocessor.transform(df_fe)
        probs = model.predict_proba(df_processed)[:, 1]
        
        results = []
        for i, prob in enumerate(probs):
            results.append({
                "transaction_id": batch.transactions[i].TransactionID,
                "is_fraud": bool(prob >= threshold),
                "fraud_probability": round(float(prob), 4)
            })
            
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            "batch_size": len(batch.transactions),
            "predictions": results,
            "total_latency_ms": round(latency_ms, 2)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction error: {str(e)}"
        )
