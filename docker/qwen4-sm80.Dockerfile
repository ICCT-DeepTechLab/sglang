# Qwen4-35B-A3B-FP8 on A100 (SM80): upstream's nightly image of the same
# upstream commit, with this branch's Python package on top.
#   docker build -f docker/qwen4-sm80.Dockerfile -t sglang:qwen4-sm80 .
# The base pins the upstream commit (f157ba0e); rebuild it together with
# this tag whenever qwen4-sm80 is rebased.
FROM lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e
COPY python/ /sgl-workspace/sglang/python/
LABEL org.opencontainers.image.source="https://github.com/ICCT-DeepTechLab/sglang" \
      org.opencontainers.image.description="sglang main f157ba0e + Qwen4 on SM80: block-FP8 MoE via Marlin, split-K small-batch MoE, QSA split-KV decode, PLE offload" \
      org.opencontainers.image.licenses="Apache-2.0"
