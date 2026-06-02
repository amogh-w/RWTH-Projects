import random

import numpy as np
import torch


def fix_seed(seed: int, torch_deterministic: bool = False):
    """
    A function that can be used to fix random seeds for various libraries.

    Args:
        seed: The seed to be used for fixing random seeds.
        torch_deterministic: If True, sets `torch.backends.cudnn.deterministic` to True. This is useful for reproducible
            results when using the `torch` library. It forces `torch` to use deterministic algorithms for the CUDA
            backend. However, this does not make algorithm selection itself deterministic. Default is False.

    Notes:
        Most libraries have their own functions, function arguments or constructor arguments to fix random seeds. For
        example, `rl_zoo3.train` accepts a `--seed` flag.

        There are still some library classes that require more setup. A typical example is the `torch` library. The
        `torch.Generator` class used for loading datasets accepts a `manual_seed` argument. And this argument is not set
        based on the global seed. When using these classes, make sure to fix the seed.

        For an experiment that does not rely on this method but uses already existing flags, take a look at
        `week3/a2c-banana-v0.py`.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic
