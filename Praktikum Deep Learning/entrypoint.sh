#!/usr/bin/zsh
#
# This script is the entrypoint for the SLURM job. It is responsible for setting up the environment and running the program.

# We only require to load the system libraries that we cannot statically link against. The rest of the dependencies are
# provided by the nix environment. In this case, we need to load the CUDA and Glibc libraries.
#
# This has to happen before we attempt to load the nix environment, since it relies on a Glibc implementation.
echo "Loading lmod modules..."
module load GCCcore/.13.2.0 CUDA/12.1.1

echo "Configuring Intel MKL..."
if [[ ! -a $HOME/.numpy-site.cfg ]]; then
    {
        echo "[mkl]"
        echo "library_dirs = $MKLROOT/lib/intel64"
        echo "include_dirs = $MKLROOT/include"
        echo "mkl_libs = mkl_rt"
        echo "lapack_libs ="
    } > "$HOME"/.numpy-site.cfg
fi

# Create the nix environment we will use later on.
./scripts/create-env

# RUN SCRIPT.
