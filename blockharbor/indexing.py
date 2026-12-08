def verify_rows(rows, cols, geometry, stripes):
    expected, blocks = geometry.counts(rows,cols)
    if len(stripes) != expected:
        raise ValueError('unexpected block row count')
    for i,stripe in enumerate(stripes):
        previous = -1
        for tile in stripe:
            if not previous < tile.column < blocks:
                raise ValueError('tile columns must be ordered and unique')
            height,width = geometry.extents(rows,cols,i,tile.column)
            if len(tile.values) != height*width:
                raise ValueError('tile size differs from geometry')
            previous = tile.column
