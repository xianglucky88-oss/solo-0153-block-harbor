from struct import Struct

MAGIC = b'BHBR\x01\x00'
HEADER = Struct('<6sIIHH')
COUNT = Struct('<I')
COEFFICIENT = Struct('<d')
