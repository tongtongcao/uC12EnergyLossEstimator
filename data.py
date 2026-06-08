import numpy as np

def read_energy_loss_data(filename):
    """
    Read CSV where each line is one event:

        x1, y1, tx1, ty1, theta1, phi1, x2, y2, p2, tx2, ty2, theta2, phi2, particleType, deltaE

    Parameters
    ----------
    filename : str

    Returns
    -------
    features : np.ndarray
        shape = [N, 13]
        columns: x1, y1, tx1, ty1, theta1, phi1 for plane1
        columns: x2, y2, p2, tx2, ty2, theta2, phi2 for plane2

    particleTypes : np.ndarray
        shape = [N]

    deltaE : np.ndarray
        shape = [N]
    """

    features = []
    particleTypes = []
    deltaEs = []

    with open(filename, "r") as f:

        lines = [
            line.strip()
            for line in f
            if line.strip() != ""
        ]

    for i, line in enumerate(lines):

        vals = [
            float(x)
            for x in line.split(",")
        ]

        if len(vals) != 15:

            raise ValueError(
                f"Line {i+1}: expected 15 values "
                f"(x,y,p,tx,ty,particleType,deltaE), "
                f"got {len(vals)}"
            )

        #
        # unpack
        #
        x1, y1, tx1, ty1, theta1, phi1, x2, y2, p2, tx2, ty2, theta2, phi2, ptype, dE = vals

        features.append([x2, y2, p2, tx2, ty2])

        particleTypes.append(int(ptype))

        deltaEs.append(np.log(dE))

    #
    # convert
    #
    features = np.array(features, dtype=np.float32)

    particleTypes = np.array(particleTypes, dtype=np.int64)

    deltaEs = np.array(deltaEs, dtype=np.float32)

    return features, particleTypes, deltaEs

# Example usage
if __name__ == "__main__":

    features, particleTypes, deltaEs = (read_energy_loss_data("state_energyloss.csv"))

    print(f"Read {len(features)} samples")

    print("\nFeatures shape:")
    print(features.shape)

    print("\nParticle types shape:")
    print(particleTypes.shape)

    print("\nDelta_E shape:")
    print(deltaEs.shape)

    print("\nFirst sample:")

    print("x, y, p, tx, ty =", features[0])

    print("particle_type =", particleTypes[0])

    print("delta_E =", deltaEs[0])