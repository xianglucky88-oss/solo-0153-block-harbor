def block_rows(sparse, stripe_index):
    for tile in sparse.stripes[stripe_index]:
        height,width = sparse.geometry.extents(sparse.rows,sparse.cols,stripe_index,tile.column)
        start = tile.column*sparse.geometry.cols
        for local in range(height):
            yield local,start,tile.values[local*width:(local+1)*width]
