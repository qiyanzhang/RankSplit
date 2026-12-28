"""Model compatibility layer for the original TensorFlow 1.x environment."""

import json
import h5py
from keras.models import model_from_json


def load_frozen(weights):
    # Translate serialization metadata from Keras 2.8 to the local Keras 2.3.
    # Initializers only allocate tensors; every stored tensor is then loaded.
    with h5py.File(weights, "r") as f:
        config = json.loads(f.attrs["model_config"])
    if config["class_name"] == "Functional":
        config["class_name"] = "Model"
    layers = config["config"]
    if isinstance(layers, dict):
        layers = layers["layers"]
    for layer in layers:
        options = layer["config"]
        if layer["class_name"] == "BatchNormalization" and isinstance(
            options["axis"], list
        ):
            (options["axis"],) = options["axis"]
        if (
            options.pop("ragged", False)
            or options.pop("groups", 1) != 1
            or options.pop("keepdims", False)
        ):
            raise ValueError("Unsupported input or convolution configuration")
        for key in list(options):
            if key.endswith("_initializer"):
                options[key] = "zeros"
            elif key.endswith("_regularizer"):
                options[key] = None
    model = model_from_json(json.dumps(config))
    model.load_weights(weights)
    return model
