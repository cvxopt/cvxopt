#!/bin/bash
set -e

ARCH=$(uname -m)

if ldd --version 2>&1 | grep -q musl; then
    # Musl libc
    apk add --no-cache openblas-dev suitesparse-dev fftw-dev glpk-dev gsl-dev
    LIB_PATH="/usr/lib"
else
    # Glibc
    if [ "$ARCH" == "riscv64" ]; then
        dnf install -y openblas-devel fftw-devel patch
        LIB_PATH="/usr/lib64"
        SUITESPARSE_VERSION=7.11.0
        SUITESPARSE_SHA256=93ed4c4e546a49fc75884c3a8b807d5af4a91e39d191fbbc60a07380b12a35d1
        curl -fsSL -o "v${SUITESPARSE_VERSION}.tar.gz" "https://github.com/DrTimothyAldenDavis/SuiteSparse/archive/v${SUITESPARSE_VERSION}.tar.gz"
        echo "${SUITESPARSE_SHA256}  v${SUITESPARSE_VERSION}.tar.gz" | sha256sum -c -
        tar xzf "v${SUITESPARSE_VERSION}.tar.gz"
    else
        yum install -y openblas-devel suitesparse-devel fftw-devel gsl-devel
        dnf install -y epel-release && yum install -y glpk-devel
        if [ "$ARCH" == "x86_64" ] || [ "$ARCH" == "aarch64" ]; then
            LIB_PATH="/usr/lib64"
        elif [ "$ARCH" == "i686" ]; then
            LIB_PATH="/usr/lib"
        else
            echo "Unknown architecture: $ARCH"
            exit 1
        fi
    fi
fi

# Build DSDP
curl -fsSL -o DSDP5.8.tar.gz https://www.mcs.anl.gov/hs/software/DSDP/DSDP5.8.tar.gz
DSDP_SHA256=26aa624525a636de272c0b329e2dfd01a0d5b7827f1c1c76f393d71e37dead70
echo "${DSDP_SHA256}  DSDP5.8.tar.gz" | sha256sum -c -
rm -rf DSDP5.8
tar xzf DSDP5.8.tar.gz
export CC=gcc
if [ "$ARCH" == "riscv64" ]; then
    DSDP_MAKE_ARGS=(OPTFLAGS="-O2 -fPIC")
else
    DSDP_MAKE_ARGS=()
fi
(cd DSDP5.8 && patch -p1 < ../.github/workflows/dsdp.patch && make "${DSDP_MAKE_ARGS[@]}" LAPACKBLAS="-L$LIB_PATH -lopenblas" PREFIX=/usr/local DSDPROOT=`pwd` install)
