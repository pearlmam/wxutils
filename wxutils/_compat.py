# -*- coding: utf-8 -*-

class MissingModule:
    """Placeholder for missing optional dependencies."""
    def __init__(self, name):
        self._name = name

    def __getattr__(self, item):
        raise ImportError(
            f"The '{self._name}' package is required to use '{self._name}.{item}'. "
            f"Please install it using 'pip install {self._name}'."
        )
      

