def parse_features(incoming, expected_features):
    parts = incoming.split(",")
    if len(parts) != expected_features:
        raise ValueError(f"Expected {expected_features} values, got {len(parts)}")
    values = []
    for part in parts:
        values.append(float(part.strip()))
    return values
