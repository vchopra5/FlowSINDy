# -*- coding: utf-8 -*-
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("DeePyMoD")
except PackageNotFoundError:
    __version__ = "unknown"

from .model.deepmod import *
