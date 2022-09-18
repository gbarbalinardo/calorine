Source files for building pybind interface for use in the `nepy` module. Based on the CPU only implementation in `tools/nep_related/nep_cpu` in GPUMD.

The pybind interface is defined in `nepy`. These source files where copied from `tools/nep_related/nep_cpu` for enabling recompilation of the pybind interface.

The pybind interface can be compiled locally with the following command:

```bash
c++ -O3 -Wall -shared -std=c++11 -fPIC -I/usr/include/python3.8 nepy.cpp -o _nepy$(python3-config --extension-suffix) && export PYTHONPATH=$PWD:${PYTHONPATH}
```

The files where copied from GPUMD@f76237c692ce286d27afb37dafcbb2874551a6a7 (v3.3.1) on master, on te 12/09/2022.

`expected_descriptors` contains reference descriptors from `nep_cpu`.
