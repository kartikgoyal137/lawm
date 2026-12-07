import numpy as np


def confusion(real, latent, num_real, num_latent):
    counts = np.zeros((num_real, num_latent), dtype=np.int64)
    np.add.at(counts, (np.asarray(real).ravel(), np.asarray(latent).ravel()), 1)
    return counts


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mutual_information(counts):
    joint = counts / counts.sum()
    pu, pa = joint.sum(1), joint.sum(0)
    mask = joint > 0
    mi = float((joint[mask] * np.log2(joint[mask] / (pu[:, None] * pa[None, :])[mask])).sum())
    hu, ha = entropy_bits(pu), entropy_bits(pa)
    nmi = mi / np.sqrt(hu * ha) if hu > 0 and ha > 0 else 0.0
    return mi, nmi, hu, ha
