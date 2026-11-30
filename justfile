set positional-arguments

# Extra arguments go to pytest, e.g. just test tests/test_condense.py -x
# Run the tests in parallel, one worker per performance core less one
test *args:
    #!/usr/bin/env sh
    n=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)
    n=$(( n > 1 ? n - 1 : 1 ))
    echo "Running pytest with $n workers"
    uv run --with pytest-xdist pytest -n "$n" "$@"
