import pandas as pd
import pytest

import data


@pytest.fixture(scope="session")
def train():
    return data.load_train()


@pytest.fixture(scope="session")
def test_cycles():
    return data.load_test()


@pytest.fixture(scope="session")
def truth():
    return data.load_test_truth()


@pytest.fixture
def toy():
    """Two engines that fail after 3 and 2 cycles, with rows deliberately out of order."""
    return pd.DataFrame({"unit": [2, 1, 1, 2, 1], "cycle": [2, 3, 1, 1, 2]})
