from sklearn.model_selection import train_test_split
import pandas as pd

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


if __name__ == "__main__":
    print ("To be executed in notebook 4")
