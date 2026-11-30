"""Resolve historical configuration names in trusted local checkpoints."""

import pickle

from .config import ModelConfig, TrainConfig


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {'src.config', 'src.stage1.config', 'stage1.config', 'chronoregnet_stage1.config'}:
            if name == 'ModelConfig':
                return ModelConfig
            if name == 'TrainConfig':
                return TrainConfig
        return super().find_class(module, name)


load = pickle.load
loads = pickle.loads
