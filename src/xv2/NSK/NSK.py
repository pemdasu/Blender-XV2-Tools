from dataclasses import dataclass
from pathlib import Path

from ...utils.binary import u32
from ..consts import EMD_SIGNATURE, ESK_SIGNATURE, NSK_EMD_OFFSET_ADDRESS
from ..EMD import EMD_File, parse_emd_bytes
from ..ESK import ESK_File, parse_esk_bytes


@dataclass
class NSK_File:
    esk_file: ESK_File
    emd_file: EMD_File


def nsk_emd_offset(data: bytes) -> int | None:
    if len(data) < NSK_EMD_OFFSET_ADDRESS + 4:
        return None
    offset = u32(data, NSK_EMD_OFFSET_ADDRESS)
    if offset <= 0 or offset + 4 > len(data) or u32(data, offset) != EMD_SIGNATURE:
        return None
    return offset


def parse_nsk_bytes(data: bytes) -> NSK_File:
    if len(data) < 24:
        raise ValueError("NSK file is too small.")

    if u32(data, 0) != ESK_SIGNATURE:
        raise ValueError('NSK file does not start with the "#ESK" signature.')

    emd_offset = nsk_emd_offset(data)
    if emd_offset is None:
        raise ValueError('Could not locate "#EMD" signature at header-defined NSK offset.')

    esk_file = parse_esk_bytes(data)
    emd_file = parse_emd_bytes(data[emd_offset:])
    return NSK_File(esk_file=esk_file, emd_file=emd_file)


def parse_nsk(path: str) -> NSK_File:
    return parse_nsk_bytes(Path(path).read_bytes())
