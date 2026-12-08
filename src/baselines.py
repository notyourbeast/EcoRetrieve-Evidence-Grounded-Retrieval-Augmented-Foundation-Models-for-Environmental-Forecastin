import numpy as np


def persistence(context, horizon):
    return np.repeat(context[:, -1:, 0], horizon, axis=1)


def seasonal_persistence(context, horizon):
    hours = np.arange(horizon) % 24
    return context[:, -24:, 0][:, hours]


def specialist_features(context):
    return np.column_stack([
        context[:, :, 0],
        context[:, -1, :],
        context.mean(axis=1),
        context.std(axis=1),
        context.min(axis=1),
        context.max(axis=1),
    ])


def train_specialist(train, seed):
    from xgboost import XGBRegressor

    features = specialist_features(train.context)
    models = []
    for target in train.target.T:
        model = XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.07,
            tree_method="hist", n_jobs=1, random_state=seed,
        )
        model.fit(features, target)
        models.append(model)
    return models


def predict_specialist(models, context):
    features = specialist_features(context)
    return np.column_stack([model.predict(features) for model in models])
