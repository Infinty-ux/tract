#!/bin/sh

cd "$(dirname "$0")"
set -eu

: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"

ran=
for rt in metal cuda
do
    case " ${TRACT_RUNTIMES:-} " in
        *" --$rt "*) ;;
        *) continue ;;
    esac
    ran=1
    case $rt in
        metal) prefix=Metal; knob=TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS ;;
        cuda) prefix=Cuda; knob=TRACT_CUDA_DISALLOW_MID_GRAPH_READBACKS ;;
    esac

    $TRACT_RUN covered --$rt dump -q --assert-op-count ${prefix}Sin 1
    $TRACT_RUN host-prologue --$rt dump -q --assert-op-count IsNan 1 --assert-op-count ${prefix}Not 1
    $TRACT_RUN fallback --$rt dump -q --assert-op-count IsNan 1 --assert-op-count ${prefix}Sin 1

    env $knob=true $TRACT_RUN covered --$rt dump -q
    env $knob=true $TRACT_RUN host-prologue --$rt dump -q
    if env $knob=true $TRACT_RUN fallback --$rt dump -q 2>/dev/null
    then
        echo "$knob=true accepted a mid-graph readback on $rt"
        exit 1
    fi
done

[ -n "$ran" ] || echo "Skipped (requires Metal or CUDA)"
