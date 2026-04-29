# 🍷 MLflow + AWS MLOps Project (ElasticNet Wine Quality)

This project demonstrates a complete **end-to-end MLOps workflow** using:

- Scikit-learn (model training)
- MLflow (experiment tracking + model registry)
- AWS EC2 (remote MLflow server)
- AWS S3 (artifact storage)

---

## 🚀 Project Overview

We train an **ElasticNet regression model** on the Wine Quality dataset and:

- Track experiments with MLflow
- Log parameters and metrics
- Store models remotely on AWS
- Register models in MLflow Model Registry

---

## 🧠 Key Features

- ✅ Remote MLflow Tracking Server (EC2)
- ✅ S3 Artifact Storage
- ✅ Model Registry Integration
- ✅ Parameterized training (alpha, l1_ratio)
- ✅ Reproducible experiments

---

## 📁 Project Structure

```
MLdev_ops/
│
├── .venv/                  # Virtual environment
├── aws/
│   └── app.py              # Main training script
├── winequality-red.csv     # Dataset
├── Instrution_AWS.md       # AWS setup notes
└── README.md
```

---

## ⚙️ Setup Instructions

### 1️⃣ Activate Virtual Environment

```bash
.venv\Scripts\activate   # Windows
```

---

### 2️⃣ Install Dependencies

```bash
python -m pip install pandas numpy scikit-learn mlflow boto3
```

---

### 3️⃣ Configure AWS

```bash
aws configure
```

Set the following:

- Access Key  
- Secret Key  
- Region: `eu-north-1`  

---

### 4️⃣ Run MLflow Server (on EC2)

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --default-artifact-root s3://<your-bucket-name>
```

---

### 5️⃣ Run Training Script

```bash
python aws/app.py
```

Optional:

```bash
python aws/app.py 0.3 0.7
```

---

## 📊 Output Example

```
Elasticnet model (alpha=0.500000, l1_ratio=0.500000):
  RMSE: 0.7436
  MAE: 0.6042
  R2: 0.1060
```

---

## 🔗 MLflow UI

http://<your-ec2-ip>:5000

---

## 🧪 What Gets Logged

**Parameters**
- alpha  
- l1_ratio  

**Metrics**
- RMSE  
- MAE  
- R² score  

**Artifacts**
- Trained model  
- Environment files  
- Model signature  

---

## 🧱 Tech Stack

- Python  
- Scikit-learn  
- MLflow  
- AWS EC2  
- AWS S3  
- Boto3  

---

## ⚠️ Important Lessons Learned

```python
mlflow.set_tracking_uri(...)
```

Must be set before starting a run.

Use:

```bash
python -m pip install ...
```

Ensure:
- Correct AWS region  
- Proper S3 endpoint  
- Correct virtual environment  

---

## 📌 Notes

This project connects:

- Local ML training  
- Remote tracking  
- Cloud storage  
- Model lifecycle management  



