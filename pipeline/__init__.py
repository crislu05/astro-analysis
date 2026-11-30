"""Analysis pipeline package.

Importing any pipeline module runs this first, so the warning filter below
applies to every script (detect, calibrate, classifier, number_counts) and to
the injection worker processes.
"""

import warnings

# Silence library API-rename notices such as
# "'npixels' was deprecated in version 3.0 and will be removed in version 4.0".
# They are about photutils/astropy argument names, not about the data.
warnings.filterwarnings("ignore", message=r".*deprecated in version")
