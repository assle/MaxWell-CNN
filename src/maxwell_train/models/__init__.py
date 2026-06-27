"""Surrogate-model architectures for the first-version training workflow.

Kept behind the training-side module boundary (ADR-0005): model code must not
import the Meep backend. Architectures depend only on PyTorch.
"""
