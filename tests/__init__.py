"""Finite examples for the sequential I/O model."""


def extended(test):
    """Mark a costly independent search or integration check; never skip by default."""
    test.extended = True
    return test
