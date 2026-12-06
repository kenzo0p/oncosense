import random

import numpy as np
import pytest

from lungrisk.common.seeds import make_rng, set_global_seed


def draw():
    return random.random(), np.random.rand()  # noqa: NPY002 (testing the legacy global RNG)


def test_global_seed_is_reproducible():
    set_global_seed(123)
    first = draw()
    set_global_seed(123)
    assert draw() == first


def test_torch_is_seeded():
    torch = pytest.importorskip("torch")
    set_global_seed(5)
    a = torch.rand(3)
    set_global_seed(5)
    assert torch.equal(a, torch.rand(3))
    assert torch.backends.cudnn.deterministic is True


def test_make_rng_independent_and_reproducible():
    assert make_rng(1).random() == make_rng(1).random()
    assert make_rng(1).random() != make_rng(2).random()


@pytest.mark.parametrize("bad", [-1, 1.5, "1", True])
def test_rejects_bad_seed(bad):
    with pytest.raises(ValueError):
        set_global_seed(bad)
