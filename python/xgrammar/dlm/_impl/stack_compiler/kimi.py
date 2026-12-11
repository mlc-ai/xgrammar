"""Full atomic Kimi envelope around the native selective-stack RTN.

Cold encoding uses disjoint codewords: ordinary byte b -> (0,b), control k ->
(1,k). No ordinary spelling, even across token boundaries, can impersonate a
control. The counter grammar consumes physical controls and ordinary bytes on
separate transitions.
"""

from dataclasses import dataclass

from .option import StackSchema


def encode_ordinary(data):
    result = bytearray(2 * len(data))
    result[1::2] = data
    return bytes(result)


@dataclass
class KimiStackSchema(StackSchema):
    control_token_ids: tuple = ()
