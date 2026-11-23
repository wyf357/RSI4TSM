"""Small CPU tests avoid multithreading overhead; production settings are separate."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def single_threaded_torch_tests():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
