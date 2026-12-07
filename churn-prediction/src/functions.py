from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

def prepare_data(df: pd.DataFrame):

    df = df.drop(
        columns=df.select_dtypes(
            include=["datetime"]
        ).columns
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns="churn_within_10days"),
        df["churn_within_10days"],
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


def model_pipe(model, features: list[str], categorical: list[str]):

    preprocessor = ColumnTransformer([
        ("scaler", StandardScaler(), features),
        ("encoding", OneHotEncoder(handle_unknown="ignore"), categorical)
    ]) #handle_unknown gère les catégories qui n'étaient pas présentes
       #dans le train set quand on a fit transform, mais qui le sont dans
       #le test set. par défaut c'est handle_unknown="error".
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ]) #par défaut, remainder="drop", donc les colonnes
       #qui sont ni dans features, ni categorical, elles tej !

    return pipe


def model_score(
        X_train,
        X_test,
        y_train,
        y_test,
        model, 
        num_features: list[str], 
        cat_features: list[str]
    ):

    pipe = model_pipe(model, num_features, cat_features)

    pipe.fit(X_train, y_train)

    y_test_pred = pipe.predict(X_test)
    y_test_proba = pipe.predict_proba(X_test)

    bal_acc_score = balanced_accuracy_score(y_test, y_test_pred)
    roc = roc_auc_score(y_test, y_test_proba)[:,1]

    return bal_acc_score, roc





if __name__ == "__main__":
    print ("To be executed in notebook 4")

    
