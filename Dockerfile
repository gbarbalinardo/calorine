# Base image
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

# Base packages
ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Gothenburg
RUN \
  apt-get update -qy && \
  apt-get upgrade -qy && \
  apt-get install -qy \
    git \
    graphviz \
    pandoc \
    python3-pip \
    zip

RUN \
  pip3 install --upgrade \
    pip \
  && \
  pip3 install --upgrade \
    build \
    coverage \
    flake8 \
    flake8-quotes \
    nbmake \
    pytest \
    setuptools \
    setuptools_scm \
    twine \
    xdoctest

# Packages needed for calorine including examples
RUN \
  pip3 install \
    ase \
    matplotlib \
    numpy \
    pandas \
    phonopy \
    pybind11 \
    scikit-learn \
    seekpath

# Packages for building documentation
RUN \
  pip3 install --upgrade \
    sphinx \
    sphinx_autodoc_typehints \
    sphinx-rtd-theme \
    pydata-sphinx-theme \
    sphinx_sitemap \
    sphinxcontrib-bibtex \
    sphinx-design \
    nbsphinx

# Add hiphive
RUN \
  pip3 install \
    hiphive

# Install GPUMD
RUN \
  git clone https://github.com/brucefan1983/GPUMD.git && \
  cd GPUMD && \
  git checkout v4.2 && \
  cd src && \
  make CFLAGS="-std=c++14 -O3 -arch=sm_72 -DDEBUG" -j4 && \
  mv gpumd nep /usr/local/bin/ && \
  cd ../.. && \
  rm -fr GPUMD

CMD /bin/bash
