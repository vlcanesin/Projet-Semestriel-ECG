import functools
import types

class ModelPipeline:
    def __init__(self, model, trainfn):
        self.model = model

        # Dynamically wrap the trainfn to look like it's the method itself
        @functools.wraps(trainfn)
        def train(self, *args, **kwargs):
            return trainfn(self.model, *args, **kwargs)

        self._trainfn = trainfn
        self.train = types.MethodType(train, self)

