def coefficient_visits(sparse):
    return sum(len(tile.values) for stripe in sparse.stripes for tile in stripe)
