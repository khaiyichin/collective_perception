#!/bin/bash
# Authors' unit tests: pytest (static simulator) and Catch2 (dynamic simulator).
cd /collective_perception/collective_perception_static || exit 1
python3 -m pytest -q -p no:cacheprovider tests; a=$?
cd ../collective_perception_dynamic/build_debug || exit 1
./tests/tests; b=$?
./tests/test_custom_beta_cdf_gsl | tail -n 5; c=${PIPESTATUS[0]}
echo "pytest exit $a, Catch2 exit $b, beta cdf exit $c"
