def maximum_error(reference, actual):
    return max(abs(a-b) for ref,row in zip(reference,actual,strict=True)
               for a,b in zip(ref,row,strict=True))
