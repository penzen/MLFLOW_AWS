import os 
import sys 
import pandas as pd 
import numpy as np 
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from urllib.parse import urlparse
import mlflow
from mlflow.models.signature import infer_signature
import mlflow.sklearn

import logging

logging.basicConfig(level = logging.WARN)
logger = logging.getLogger(__name__)

def eval_metrics(actual,pred):
    rmse = np.sqrt(mean_squared_error(actual,pred))
    mae = mean_absolute_error(actual,pred)
    r2 = r2_score(actual,pred)
    return rmse,mae,r2 



if __name__ == "__main__":
    ## data ingestion/ reading dataset, wine quality dataset

    data = pd.read_csv("winequality-red.csv", sep=";")

    train,test = train_test_split(data,random_state= 42)

    x_train = train.iloc[ :,:-1].values
    x_test = test.iloc[ :,:-1].values
    y_train = train.iloc[ :,-1].values
    y_test = test.iloc[ :,-1].values

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5 # user input, if no argument then its 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    
    remote_server_uri = "http://ec2-51-20-6-192.eu-north-1.compute.amazonaws.com:5000"
    mlflow.set_tracking_uri(remote_server_uri) # aws remote server

    with mlflow.start_run():
        lr = ElasticNet(alpha = alpha, l1_ratio= l1_ratio, random_state= 42)
        lr.fit(x_train,y_train)

        predicted_quality = lr.predict(x_test)
        (rmse, mae, r2 ) = eval_metrics(y_test,predicted_quality)

        print("Elasticnet model (alpha={:f}, l1_ratio={:f}):".format(alpha, l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)

        # for the remote server AWS we need to set it up 



        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(
                lr,"model",registered_model_name="Elasticnet_wine_red"
            )
        else:
            mlflow.sklearn.log_model(lr,"model")


    
    

