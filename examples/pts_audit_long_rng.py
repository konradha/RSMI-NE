"""Scalar, architecture-independent Philox4x32-10 proposal reference (audit only)."""
U32 = (1 << 32) - 1
U64 = (1 << 64) - 1
SEED = 0x4e482d4155444954
# Exact Random123 KATs, https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
KAT = [((0,)*4, 0, (0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)),
       ((U32,)*4, U64, (0x408f276d,0x41c83b0e,0xa20bc7c6,0x6d5451fd)),
       ((0x243f6a88,0x85a308d3,0x13198a2e,0x03707344),0x299f31d0a4093822,
        (0xd16cfe09,0x94fdcceb,0x5001e420,0x24126ea1))]


def stream_id(b, radius, parent, center, start):
    if not (b in (8,9) and 1 <= radius <= 7 and 0 <= parent < 128 and 0 <= center < 8 and start in (0,1)):
        raise ValueError('outside declared campaign roster')
    return (((((b-8)*7 + radius-1)*128 + parent)*8 + center)*2 + start)


def philox(counter, key):
    a,b,c,d = counter
    if not all(0 <= v <= U32 for v in counter) or not 0 <= key <= U64:
        raise ValueError('counter/key outside word range')
    k,l = key & U32,key >> 32
    for _ in range(10):
        ah,al = divmod(a*0xd2511f53, 1 << 32)
        ch,cl = divmod(c*0xcd9e8d57, 1 << 32)
        a,b,c,d = ch ^ b ^ k,cl,ah ^ d ^ l,al
        k,l = (k + 0x9e3779b9) & U32,(l + 0xbb67ae85) & U32
    return a,b,c,d


def words(attempt, stream, seed=SEED):
    if not 0 <= attempt <= U64:
        raise ValueError('invalid absolute attempt')
    for block in range(1 << 32):
        yield from philox((attempt & U32,attempt >> 32,stream,block),seed)
    raise OverflowError('per-attempt Philox block domain exhausted')


def proposal(attempt, stream, n, seed=SEED):
    if not 1 <= n <= U32:
        raise ValueError('invalid cavity size')
    w = words(attempt,stream,seed)
    def site():
        for v in w:
            index,low = divmod(v*n,1 << 32)
            if low >= (1 << 32) % n:
                return index
    return site(),site(),(next(w) << 32) | next(w)
