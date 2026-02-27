import pandas as pd

def generate_reason(row):
    if row["compliance_rate"] > 0.95:
        return "Top GST compliance record"
    elif row["avg_price"] == row["min_avg_price"]:
        return "Most cost-effective vendor"
    elif row["delivery_days"] <= 2:
        return "Fastest delivery available"
    elif row["itc_mismatch_ratio"] < 0.02:
        return "Low ITC mismatch risk"
    else:
        return "Balanced vendor performance"


def rank_vendors(model, encoder, item_name, dataset):
    if item_name not in dataset["item_name"].unique():
        return None

    # Filter vendors for item
    filtered = dataset[dataset["item_name"] == item_name].copy()

    # Encode item
    item_encoded = encoder.transform([item_name])[0]
    filtered["item_encoded"] = item_encoded

    # Features
    X = filtered[[
        "item_encoded",
        "compliance_rate",
        "avg_price",
        "delivery_days",
        "itc_mismatch_ratio",
        "reliability_score"
    ]]

    # Predict scores
    filtered["predicted_score"] = model.predict(X)

    # Sort by score
    filtered = filtered.sort_values(by="predicted_score", ascending=False)

    # Add min_avg_price for comparison in generate_reason
    filtered["min_avg_price"] = filtered["avg_price"].min()

    # Add dynamic reason
    filtered["dynamic_reason"] = filtered.apply(generate_reason, axis=1)

    return filtered[[
        "vendor_name",
        "predicted_score",
        "dynamic_reason"
    ]].to_dict(orient="records")