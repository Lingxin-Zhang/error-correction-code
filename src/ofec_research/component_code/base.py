from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray


class BDDStatus(str, Enum):
    VALID_CODEWORD = "valid_codeword"
    CORRECTED = "corrected"
    DECODE_FAILURE = "decode_failure"


class ComponentCode(ABC):
    n: int
    k: int

    @abstractmethod
    def encode(self, info_bits: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Encode k information bits into n codeword bits."""

    @abstractmethod
    def bdd_decode(
        self, codeword_bits_hard: NDArray[np.uint8]
    ) -> tuple[NDArray[np.uint8], BDDStatus, list[int], dict[str, Any]]:
        """BDD decode hard bits with status and debug metadata."""

