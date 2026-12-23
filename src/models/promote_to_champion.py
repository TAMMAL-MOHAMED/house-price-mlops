from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="http://localhost:5000")

client.set_registered_model_alias(
    name="house-price-prediction-mlops",
    alias="champion",
    version=3,
)

client.delete_registered_model_alias(
    name="house-price-prediction",
    alias="challenger",
)

client.set_model_version_tag(
    name="house-price-prediction-mlops",
    version=3,
    key="validation_status",
    value="passed",
)

print("Version 3 promoted to @champion.")

# from mlflow import MlflowClient

# client = MlflowClient(tracking_uri="http://localhost:5000")
# client.delete_registered_model(name="house-price-prediction")