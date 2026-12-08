from .artifact_reader import Reader
from .geometry import Geometry
from .sparse import Sparse
from .tile import Tile
from .wire_format import MAGIC, HEADER, COUNT, COEFFICIENT

def export(sparse):
    data = bytearray(HEADER.pack(MAGIC,sparse.rows,sparse.cols,sparse.geometry.rows,sparse.geometry.cols))
    for stripe in sparse.stripes:
        data.extend(COUNT.pack(len(stripe)))
        for tile in stripe:
            data.extend(COUNT.pack(tile.column))
            for value in tile.values:
                data.extend(COEFFICIENT.pack(value))
    return bytes(data)

def restore(blob):
    reader = Reader(blob)
    magic,rows,cols,h,w = reader.read(HEADER)
    if magic != MAGIC or not rows or not cols:
        raise ValueError('invalid format version or matrix dimensions')
    geometry = Geometry(h,w)
    stripes,columns = geometry.counts(rows,cols)
    if stripes > reader.remaining//COUNT.size:
        raise ValueError('truncated block row index')
    result = []
    for i in range(stripes):
        count, = reader.read(COUNT)
        if count > columns or count > reader.remaining//COUNT.size:
            raise ValueError('invalid tile count')
        stripe = []
        for _ in range(count):
            j, = reader.read(COUNT)
            if j >= columns or (stripe and j <= stripe[-1].column):
                raise ValueError('invalid tile column')
            height,width = geometry.extents(rows,cols,i,j)
            if height*width > reader.remaining//COEFFICIENT.size:
                raise ValueError('truncated coefficient data')
            stripe.append(Tile(j,tuple(reader.read(COEFFICIENT)[0] for _ in range(height*width))))
        result.append(tuple(stripe))
    if reader.remaining:
        raise ValueError('trailing artifact data')
    return Sparse(rows,cols,geometry,result)
