from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.metrics import roc_curve
import numpy as np
from lightgbm import LGBMClassifier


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


def model_cv_score(
        X_train,
        y_train,
        model,
        num_features: list[str],
        cat_features: list[str],
        param_grid: dict
    ):

    pipe = model_pipe(model, num_features, cat_features)

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    #CV: we can't perform a classic K-fold cross validation for
        #2 reasons:
    
        #1) we want the users to be distinct between the fit and the val
        #set. A classic K-fold would lead to observations in the fit 
        #and val set having the same users. In this case, as there is 
        #high correlation between observations with the same user, the 
        #estimation of the model would be overestimated.
    
        #2) we don't want to predict the churn of past observations using
        #future observations. We must always make sure that the fit observations
        #have cutoff dates preceding the ones of the val observations.
    
        #To make things simpler, we will tackle the first problem only.
        #By creating fit and val folds with distinct users, we mitigate
        #the issue of knowing the future to predict the past : it is no 
        #problem to have future values of a completely user to predict 
        #if a user will churn or not.

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=2 #to check how things are going
    )

    grid.fit(X_train, y_train, groups=X_train["userId"])

    return grid



def optimal_ba_score(estimator, X, y):

    proba = estimator.predict_proba(X)[:, 1]

    fpr, tpr, thresholds = roc_curve(y, proba)

    return (1 + np.max(tpr - fpr)) / 2

#BA = 1/2(TPR + TNR) = 1/2(TPR + 1 - FPR)


#Only difference with model_cv_score:
#it's that the scoring is with respect to the 
#balanced accuracy, not the AUROC anymore.

def model_cv_score_ba(
    X_train,
    y_train,
    model,
    num_features: list[str],
    cat_features: list[str],
    param_grid: dict
):

    pipe = model_pipe(model, num_features, cat_features)

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring=optimal_ba_score,
        n_jobs=-1,
        verbose=2
    )

    grid.fit(
        X_train,
        y_train,
        groups=X_train["userId"]
    )

    return grid



def adversarial_validation(df_adv, features):

    X = df_adv[features]
    y = df_adv["is_test"]

    model = LGBMClassifier(
        n_estimators=200,
        num_leaves=15,
        min_child_samples=200,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
        n_jobs=1
    )

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X,
        y,
        groups=df_adv["userId"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    print("Mean AUROC:", scores.mean())
    print("Std AUROC:", scores.std())

    return scores.mean()

if __name__ == "__main__":
    print ("To be executed in notebook 4/5")

    
