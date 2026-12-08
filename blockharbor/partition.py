def partition(matrix, geometry):
    rows,cols = len(matrix),len(matrix[0])
    stripes, columns = geometry.counts(rows,cols)
    for i in range(stripes):
        parts = []
        for j in range(columns):
            height,width = geometry.extents(rows,cols,i,j)
            start = j*geometry.cols
            values = tuple(value for row in matrix[i*geometry.rows:i*geometry.rows+height]
                           for value in row[start:start+width])
            parts.append((j,values))
        yield parts
