# Source - https://stackoverflow.com/a/21163120
# Posted by asPlankBridge, modified by community. See post 'Timeline' for change history
# Retrieved 2026-03-25, License - CC BY-SA 4.0

import numpy as np
filename = "iris_weights.npz"

data = np.load(filename)
for key, value in data.items():
    np.savetxt("iris_weights" + key + ".csv", value)
