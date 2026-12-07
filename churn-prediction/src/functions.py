from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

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



if __name__ == "__main__":
    print ("To be executed in notebook 4")

    
