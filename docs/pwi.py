import numpy as np
import scipy.sparse as sp

def pwi(data: sp.sparray):  # Probability Weighted Information [2]
    data = data.copy().astype("float64")
    total_count = data.sum()
    data.data = 1 / data.data # Make data a joint distribution
    row_marginal = np.asarray(data.sum(axis=1)).reshape(-1) / total_count
    row_diag = sp.diags_array(row_marginal, dtype="float64")
    row_diag.data = 1 / row_diag.data # Multiply by inverse instead of divide
    data = row_diag @ data
    col_marginal = np.asarray(data.sum(axis=0)).reshape(-1) / total_count
    col_diag = sp.diags_array(col_marginal, dtype="float64")
    col_diag.data = 1 / col_diag.data # Multiply by inverse instead of divide
    data = data @ col_diag
    data.data = np.log2(data.data)
    return data