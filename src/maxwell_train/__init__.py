"""Training-side surrogate-model package.

Kept separate from the FDTD generation code (ADR-0005): this package must not
import the Meep backend. Shared contracts flow through the HDF5 schema.
"""
