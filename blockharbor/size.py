from .wire_format import HEADER, COUNT, COEFFICIENT

def artifact_size(sparse):
    return (HEADER.size+COUNT.size*len(sparse.stripes)+
            sum(COUNT.size+COEFFICIENT.size*len(tile.values) for stripe in sparse.stripes for tile in stripe))
