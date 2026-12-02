import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "USA Real Estate Dataset.csv"


FEATURE_COLUMNS = ["bed", "bath", "city_mapping", "state_mapping", "house_size"]
REQUIRED_COLUMNS = ["price", "bed", "bath", "city", "state", "house_size"]


def load_and_clean_data(data_path: str) -> pd.DataFrame:
    """Load the raw dataset and remove duplicates and extreme outliers."""
    df = pd.read_csv(data_path, usecols=REQUIRED_COLUMNS)
    df = df.drop_duplicates()

    df_clean = df[
        (df["price"] >= 30000)
        & (df["price"] <= 10000000)
        & (df["bed"] > 0)
        & (df["bed"] <= 10)
        & (df["bath"] > 0)
        & (df["bath"] <= 10)
        & (df["house_size"] >= 200)
        & (df["house_size"] <= 15000)
    ].dropna()

    return df_clean


def train_and_evaluate(df_clean: pd.DataFrame):
    """Split first to avoid target leakage, encode locations, train, and evaluate."""
    train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=100)

    # Compute target mean encodings strictly on the training split
    city_map = train_df.groupby("city")["price"].mean().to_dict()
    state_map = train_df.groupby("state")["price"].mean().to_dict()
    global_mean = float(train_df["price"].mean())

    train_df = train_df.copy()
    train_df["city_mapping"] = train_df["city"].map(city_map).fillna(global_mean)
    train_df["state_mapping"] = train_df["state"].map(state_map).fillna(global_mean)

    test_df = test_df.copy()
    test_df["city_mapping"] = test_df["city"].map(city_map).fillna(global_mean)
    test_df["state_mapping"] = test_df["state"].map(state_map).fillna(global_mean)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["price"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["price"]

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=100,
        random_state=100,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_predict = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_predict)
    r2 = r2_score(y_test, y_predict)

    print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"R-squared (R2) Score: {r2:.4f} ({r2 * 100:.2f}%)")

    return model, city_map, state_map, global_mean


def save_artifacts(model, city_map, state_map, global_mean: float):
    """Save the trained model, location mappings, and fallback metadata."""
    joblib.dump(model, "estimate_model.joblib")
    joblib.dump(city_map, "city_map.joblib")
    joblib.dump(state_map, "state_map.joblib")

    metadata = {
        "city_val": global_mean,
        "state_val": global_mean,
    }
    joblib.dump(metadata, "metadata.joblib")
    print("Saved model and mapping artifacts.")


def main():
    df_clean = load_and_clean_data(DATA_PATH)
    model, city_map, state_map, global_mean = train_and_evaluate(df_clean)
    save_artifacts(model, city_map, state_map, global_mean)


if __name__ == "__main__":
    main()
