# Base image for building AMD's Ryzers packages on a network that re-signs
# https certificates (the company's Zscaler). Ryzers' own recipes download from
# GitHub, PyPI and Hugging Face inside the image; without the company's
# certificates every one of those downloads is refused there.
#
# This image is Ryzers' own base image plus the certificate files this computer
# already trusts. Ryzers' files stay as shipped; the image is handed to Ryzers
# with its option --init_image.
#
# The certificates are not copied into this repository. The build reads them
# from the computer's own folder through a named build context:
#
#   docker build \
#     --build-context certs=/usr/local/share/ca-certificates \
#     -t ryzers-base-company-certificates:rocm7.14 \
#     - < scripts/ryzers_base_with_company_certificates.Dockerfile
#
#   ryzers build --init_image ryzers-base-company-certificates:rocm7.14 capx
#
# BASE_IMAGE is the init_image of the Ryzers package that is built
# (third_party/Ryzers/packages/robotics/capx/config.yaml).
ARG BASE_IMAGE=rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0
FROM ${BASE_IMAGE}

COPY --from=certs *.crt /usr/local/share/ca-certificates/
RUN update-ca-certificates

# Python's download libraries (requests, httpx, huggingface_hub) bring a
# certificate list of their own and do not read the system's unless told to.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
