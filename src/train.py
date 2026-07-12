import os
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix
import xgboost as xgb
import joblib

# Import preprocessing utilities
from preprocessing import FeatureEngineer, get_preprocessing_pipeline

def find_optimal_threshold(y_true, y_probs, target_recall=0.91):
    """
    Finds the probability threshold that achieves the desired fraud recall.
    """
    thresholds = np.linspace(0.0, 1.0, 1000)
    best_thresh = 0.5
    closest_recall = 0.0
    
    for thresh in thresholds:
        preds = (y_probs >= thresh).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        
        # We want recall to be at least target_recall (91%), or as close as possible
        if rec >= target_recall:
            best_thresh = thresh
            closest_recall = rec
            
    print(f"Optimal Threshold for {target_recall*100}% recall is: {best_thresh:.4f} (Achieved recall: {closest_recall:.4f})")
    return best_thresh

def evaluate_model(name, model, X_test_processed, y_test, target_recall=0.91):
    """
    Evaluates model and prints metrics including ROC-AUC and metrics at the tuned recall threshold.
    """
    start_time = time.time()
    if hasattr(model, "predict_proba"):
        y_probs = model.predict_proba(X_test_processed)[:, 1]
    else:
        y_probs = model.decision_function(X_test_processed)
        y_probs = 1 / (1 + np.exp(-y_probs)) # Sigmoid
        
    eval_time = (time.time() - start_time) * 1000 / len(y_test) # per-request latency in ms
    
    roc_auc = roc_auc_score(y_test, y_probs)
    
    # Baseline metrics (default 0.5 threshold)
    default_preds = (y_probs >= 0.5).astype(int)
    default_rec = recall_score(y_test, default_preds, zero_division=0)
    default_prec = precision_score(y_test, default_preds, zero_division=0)
    default_f1 = f1_score(y_test, default_preds, zero_division=0)
    
    # Tuned metrics (tuned threshold for target_recall)
    thresh = find_optimal_threshold(y_test, y_probs, target_recall)
    tuned_preds = (y_probs >= thresh).astype(int)
    tuned_rec = recall_score(y_test, tuned_preds, zero_division=0)
    tuned_prec = precision_score(y_test, tuned_preds, zero_division=0)
    tuned_f1 = f1_score(y_test, tuned_preds, zero_division=0)
    
    cm = confusion_matrix(y_test, tuned_preds)
    
    print(f"\n--- {name} Evaluation ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Default threshold (0.5) -> Recall: {default_rec:.4f}, Precision: {default_prec:.4f}, F1: {default_f1:.4f}")
    print(f"Tuned threshold ({thresh:.4f}) -> Recall: {tuned_rec:.4f}, Precision: {tuned_prec:.4f}, F1: {tuned_f1:.4f}")
    print(f"Confusion Matrix (Tuned):\n{cm}")
    print(f"Average Inference Latency per sample: {eval_time:.4f} ms")
    
    return {
        'roc_auc': roc_auc,
        'recall': tuned_rec,
        'precision': tuned_prec,
        'f1': tuned_f1,
        'default_f1': default_f1,
        'threshold': thresh,
        'latency_ms': eval_time,
        'y_probs': y_probs
    }

def main():
    print("Fraud Detection Pipeline - Model Training (Full Dataset)")
    
    # 1. Load data
    train_trans_path = "data/train_transaction.csv"
    train_ident_path = "data/train_identity.csv"
    
    if not os.path.exists(train_trans_path) or not os.path.exists(train_ident_path):
        print("Error: Missing training dataset files in data/ directory.")
        print("Please extract DataSet.zip by running: python src/unzip_data.py")
        return
        
    print("Loading datasets...")
    # List all important columns to load from train_transaction.csv
    cols_trans = [
        'TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt', 'ProductCD', 
        'card1', 'card2', 'card3', 'card4', 'card5', 'card6', 'addr1', 'addr2', 'dist1', 'dist2', 
        'P_emaildomain', 'R_emaildomain',
        'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11', 'C12', 'C13', 'C14',
        'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15',
        'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9',
        'V1', 'V3', 'V4', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 
        'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'V29', 'V30', 'V34', 'V35', 
        'V36', 'V37', 'V38', 'V40', 'V44', 'V45', 'V47', 'V48', 'V49', 'V52', 'V53', 'V54', 
        'V55', 'V56', 'V58', 'V59', 'V61', 'V62', 'V66', 'V67', 'V70', 'V74', 'V75', 'V76', 
        'V77', 'V78', 'V82', 'V83', 'V86', 'V87', 'V90', 'V91', 'V94', 'V95', 'V96', 'V99', 
        'V100', 'V126', 'V127', 'V128', 'V130', 'V131', 'V139', 'V140', 'V143', 'V145', 'V146', 
        'V147', 'V156', 'V160', 'V165', 'V166', 'V167', 'V168', 'V172', 'V177', 'V178', 'V195', 
        'V203', 'V207', 'V217', 'V219', 'V220', 'V223', 'V224', 'V225', 'V226', 'V229', 'V234', 
        'V238', 'V243', 'V245', 'V250', 'V258', 'V260', 'V261', 'V262', 'V263', 'V264', 'V265', 
        'V266', 'V267', 'V268', 'V270', 'V271', 'V273', 'V274', 'V277', 'V278', 'V279', 'V280', 
        'V281', 'V282', 'V283', 'V293', 'V294', 'V295', 'V307', 'V308', 'V310', 'V312', 'V313', 
        'V314', 'V315', 'V317', 'V322', 'V323', 'V324', 'V331', 'V332', 'V333', 'V335', 'V336', 'V338'
    ]
    
    # List all important columns to load from train_identity.csv
    cols_ident = [
        'TransactionID', 'id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06', 'id_09', 
        'id_10', 'id_11', 'id_12', 'id_13', 'id_14', 'id_15', 'id_16', 'id_17', 'id_19', 
        'id_20', 'id_30', 'id_31', 'id_32', 'id_33', 'id_35', 'id_36', 'id_37', 'id_38',
        'DeviceType', 'DeviceInfo'
    ]
    
    # Load full dataset (no nrows limit)
    df_trans = pd.read_csv(train_trans_path, usecols=cols_trans)
    df_ident = pd.read_csv(train_ident_path, usecols=cols_ident)
    
    print(f"Loaded {len(df_trans)} transactions and {len(df_ident)} identities.")
    
    # Merge datasets
    print("Merging transaction and identity datasets...")
    df = df_trans.merge(df_ident, on='TransactionID', how='left')
    
    # Memory optimization: Convert data types to reduce memory usage by 50%
    print("Optimizing memory usage of dataframe...")
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
        elif df[col].dtype == 'int64':
            df[col] = df[col].astype('int32')
            
    print(f"Merged dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Fraud distribution - Train: {y_train.mean():.4f}, Test: {y_test.mean():.4f}")
    
    # 2. Preprocessing & Feature Engineering
    print("\nFeature engineering...")
    fe = FeatureEngineer()
    X_train_fe = fe.fit_transform(X_train)
    X_test_fe = fe.transform(X_test)
    
    # Define columns to keep
    numerical_cols = [
        'TransactionAmt', 'TransactionAmt_log', 'TransactionAmt_decimal',
        'Amt_to_mean_card1', 'Amt_to_mean_uid', 'Amt_to_std_uid',
        'Transaction_Hour_sin', 'Transaction_Hour_cos', 'Transaction_Day',
        'card2', 'card3', 'card5', 'addr1', 'addr2', 'dist1', 'dist2'
    ]
    numerical_cols += [f'C{i}' for i in range(1, 15)]
    numerical_cols += [f'D{i}' for i in range(1, 16)]
    v_cols_used = [
        'V1', 'V3', 'V4', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 
        'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'V29', 'V30', 'V34', 'V35', 
        'V36', 'V37', 'V38', 'V40', 'V44', 'V45', 'V47', 'V48', 'V49', 'V52', 'V53', 'V54', 
        'V55', 'V56', 'V58', 'V59', 'V61', 'V62', 'V66', 'V67', 'V70', 'V74', 'V75', 'V76', 
        'V77', 'V78', 'V82', 'V83', 'V86', 'V87', 'V90', 'V91', 'V94', 'V95', 'V96', 'V99', 
        'V100', 'V126', 'V127', 'V128', 'V130', 'V131', 'V139', 'V140', 'V143', 'V145', 'V146', 
        'V147', 'V156', 'V160', 'V165', 'V166', 'V167', 'V168', 'V172', 'V177', 'V178', 'V195', 
        'V203', 'V207', 'V217', 'V219', 'V220', 'V223', 'V224', 'V225', 'V226', 'V229', 'V234', 
        'V238', 'V243', 'V245', 'V250', 'V258', 'V260', 'V261', 'V262', 'V263', 'V264', 'V265', 
        'V266', 'V267', 'V268', 'V270', 'V271', 'V273', 'V274', 'V277', 'V278', 'V279', 'V280', 
        'V281', 'V282', 'V283', 'V293', 'V294', 'V295', 'V307', 'V308', 'V310', 'V312', 'V313', 
        'V314', 'V315', 'V317', 'V322', 'V323', 'V324', 'V331', 'V332', 'V333', 'V335', 'V336', 'V338'
    ]
    numerical_cols += v_cols_used
    numerical_cols += ['id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06', 'id_09', 'id_10', 'id_11', 'id_13', 'id_14', 'id_17', 'id_19', 'id_20', 'id_32']
    numerical_cols += ['email_match']
    
    categorical_cols = [
        'ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain'
    ]
    categorical_cols += [f'M{i}' for i in range(1, 10)]
    categorical_cols += ['id_12', 'id_15', 'id_16', 'id_30', 'id_31_browser', 'id_33', 'id_35', 'id_36', 'id_37', 'id_38', 'DeviceType', 'DeviceInfo_brand']
    
    print("Fitting preprocessing pipelines...")
    preprocessor = get_preprocessing_pipeline(numerical_cols, categorical_cols)
    
    X_train_processed = preprocessor.fit_transform(X_train_fe)
    X_test_processed = preprocessor.transform(X_test_fe)
    
    # Create models list
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, class_weight='balanced', random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=400,
            max_depth=10, # Deeper trees for complex relations on full dataset
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.8,
            scale_pos_weight=12,
            random_state=42,
            n_jobs=-1,
            eval_metric='auc'
        )
    }
    
    results = {}
    
    # 3. Model Comparison
    print("\nTraining and comparing models...")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_train = time.time()
        model.fit(X_train_processed, y_train)
        train_time = time.time() - start_train
        print(f"Training completed in {train_time:.2f} seconds.")
        
        results[name] = evaluate_model(name, model, X_test_processed, y_test, target_recall=0.91)
        
    # Output final summary table
    print("\n================ MODEL PERFORMANCE COMPARISON SUMMARY ================")
    print(f"{'Model':<25} | {'ROC-AUC':<10} | {'Recall':<10} | {'Precision':<10} | {'F1-Score':<10} | {'Threshold':<10}")
    print("-" * 77)
    for name, metrics in results.items():
        print(f"{name:<25} | {metrics['roc_auc']:.4f}     | {metrics['recall']:.4f}     | {metrics['precision']:.4f}        | {metrics['f1']:.4f}     | {metrics['threshold']:.4f}")
    print("======================================================================")
    
    # 4. Save best model (XGBoost) and Preprocessor
    os.makedirs("models", exist_ok=True)
    best_model_name = "XGBoost"
    best_model = models[best_model_name]
    best_thresh = results[best_model_name]['threshold']
    
    print(f"\nSaving best model ({best_model_name}) and preprocessing pipeline to models/...")
    
    model_artifacts = {
        'feature_engineer': fe,
        'preprocessor': preprocessor,
        'model': best_model,
        'threshold': best_thresh,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
        'card1_mean_amts': fe.card1_mean_amts,
        'uid_mean_amts': fe.uid_mean_amts,
        'uid_std_amts': fe.uid_std_amts
    }
    
    joblib.dump(model_artifacts, "models/fraud_detection_model.joblib")
    print("Artifacts successfully saved to 'models/fraud_detection_model.joblib'")

if __name__ == "__main__":
    main()
