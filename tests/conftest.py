"""The networks here are small: one thread each is fastest, and leaves the processors to other test files."""

import torch

torch.set_num_threads(1)
