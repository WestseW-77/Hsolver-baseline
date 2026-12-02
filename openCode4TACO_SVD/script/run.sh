#!/bin/bash

# Navigate to the directory containing the Python script
cd "$(dirname "$0")/data" || exit

# Execute the Python script
python3 cusolverDGeSVD.py
python3 cusolverDSyEVD.py
python3 cusolverSGeSVD.py
python3 ourSVD.py
python3 ourUseEVD4SVD.py
python3 magma_dgesvd.py
python3 magma_sgesvd.py

# Navigate back to the original directory
cd "$(dirname "$0")"


