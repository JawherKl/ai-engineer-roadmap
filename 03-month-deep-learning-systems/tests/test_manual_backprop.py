import numpy as np

from mlp_from_scratch import MLPBinaryClassifier, PerceptronClassifier, numerical_gradient_check


def test_manual_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(9, 3))
    y = (X[:, 0] - 0.2 * X[:, 1] > 0).astype(int)
    model = MLPBinaryClassifier(3, (4, 3), activation="tanh", learning_rate=0.01, l2=1e-3, seed=2)
    errors = numerical_gradient_check(model, X, y)
    assert max(errors.values()) < 1e-5


def test_perceptron_learns_linearly_separable_data():
    X = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    model = PerceptronClassifier(learning_rate=0.1, epochs=30).fit(X, y)
    assert np.array_equal(model.predict(X), y)


def test_mlp_training_improves_loss():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    model = MLPBinaryClassifier(2, (12, 8), activation="relu", learning_rate=0.04, seed=10)
    model.fit(X[:240], y[:240], X[240:], y[240:], epochs=35, batch_size=32)
    assert model.history_[-1]["train_loss"] < model.history_[0]["train_loss"]


def test_all_supported_hidden_activations_have_correct_gradients():
    rng = np.random.default_rng(15)
    X = rng.normal(loc=0.2, scale=0.8, size=(8, 3))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    for activation in ("relu", "gelu", "sigmoid", "tanh"):
        model = MLPBinaryClassifier(3, (5, 4), activation=activation, seed=15, l2=1e-4)
        errors = numerical_gradient_check(model, X, y)
        assert max(errors.values()) < 1e-5, (activation, errors)
