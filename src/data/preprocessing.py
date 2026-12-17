
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(X):

    # Identify numerical columns
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Identify categorical columns
    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    print("Numerical features:", numerical_features)
    print("Categorical features:", categorical_features)

    # Process numerical and categorical data differently
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return preprocessor
