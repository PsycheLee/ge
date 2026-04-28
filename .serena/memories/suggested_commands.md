# Suggested commands

## Build
- `bash build.sh`
- `bash build.sh --ge_compiler`
- `bash build.sh --ge_executor`
- `bash build.sh --dflow`
- `bash build.sh --build_type=Debug`
- `bash build.sh -j16`

## Dependencies
- `bash build_third_party.sh`
- `pip3 install -r requirements.txt`

## Test
- `bash tests/run_test.sh --ut`
- `bash tests/run_test.sh --ut=<TARGET>`
- `bash tests/run_test.sh --st`
- `bash tests/run_test.sh --st=<TARGET>`
- `bash tests/run_test.sh -h`

## Cleanup
- `rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/`

## Helpful Linux utils
- `git status`, `git diff`, `git log`
- `ls`, `pwd`, `cd`
