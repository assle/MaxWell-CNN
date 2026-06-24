# tests/test_imports.py
def test_package_imports():
    import maxwell_fdtd

    assert maxwell_fdtd.__version__ == "0.1.0"
