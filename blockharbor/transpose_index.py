from .geometry import Geometry
from .sparse import Sparse
from .tile import Tile

def transposed(sparse):
    geometry = Geometry(sparse.geometry.cols,sparse.geometry.rows)
    columns,_ = geometry.counts(sparse.cols,sparse.rows)
    stripes = [[] for _ in range(columns)]
    for i,stripe in enumerate(sparse.stripes):
        for tile in stripe:
            h,w = sparse.geometry.extents(sparse.rows,sparse.cols,i,tile.column)
            values = tuple(tile.values[row*w+col] for col in range(w) for row in range(h))
            stripes[tile.column].append(Tile(i,values))
    return Sparse(sparse.cols,sparse.rows,geometry,stripes)
