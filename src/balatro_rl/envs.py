"""Factories for the project's simulated and live Balatro environments."""

from jackdaw.bridge import LiveAdapter, LiveBackend
from jackdaw.env import BalatroEnvironment, DirectAdapter


def make_simulated_env():
    return BalatroEnvironment(adapter_factory=DirectAdapter)


def make_live_env():
    return BalatroEnvironment(
        adapter_factory=lambda: LiveAdapter(LiveBackend("127.0.0.1", 12346))
    )
