import pandas as pd


def generate_test_dataframe() -> pd.DataFrame:
    dates = pd.date_range(start="2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({"value": [10, 20, 30, 40, 50]}, index=dates)
    df['value2'] = df['value'] * 1.1
    df["relative_change"] = df["value"].pct_change()
    
    df.index.name = "date"
    
    return df



if __name__ == "__main__":
    df = generate_test_dataframe()
    df2 = pd.DataFrame({
        "value": df["value"],
        "previous_value": df["value"].shift(1),
    })


    print(comparison_df)