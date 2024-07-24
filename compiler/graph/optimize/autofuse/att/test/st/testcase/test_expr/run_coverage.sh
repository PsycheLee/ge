lcov --capture --directory . --output-file coverage.info
lcov -r coverage.info "/usr/*" -o coverage.info -rc lcov_branch_coverage=1
lcov --list coverage.info