# Collective perception with imperfect sensors (IROS 2023): static (Python, graph-tool) and dynamic (ARGoS 3 + Buzz) simulators.
# Translation of apptainer/def/{argos_buzz_base,multi_agent_sim_full_no_qt}.def, without Qt and without -march=native.
#   docker build -f docker/Dockerfile -t collective-perception .        (from the root of the repository)
#   docker run --rm --init collective-perception                              # demo, ends with [demo] RESULT
#   docker run --rm --init collective-perception bash docker/run_tests.sh     # the unit tests of the repository
# Paper cells: docker/run_static.py and docker/run_dynamic.py (usage at the top of each file).
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl libfreeimage-dev \
      libfreeimageplus-dev liblua5.3-dev libprotobuf-dev lua5.3 protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

# ARGoS, Buzz and the Khepera IV plugin at the commits pinned in apptainer/def/argos_buzz_base.def
ARG JOBS=2
RUN set -e; \
    build() { mkdir -p "/tmp/$1/build"; curl -fsSL "https://github.com/$2/archive/$3.tar.gz" | tar xz -C "/tmp/$1" --strip-components=1; \
      cd "/tmp/$1/build"; cmake -DCMAKE_BUILD_TYPE=Release -DARGOS_BUILD_NATIVE=OFF -DARGOS_DOCUMENTATION=OFF \
        -DARGOS_FORCE_NO_QTOPENGL=ON -DARGOS_INSTALL_LDSOCONF=ON ../src; make -j"$JOBS"; make install; ldconfig; cd /; rm -rf "/tmp/$1"; }; \
    build argos3 ilpincy/argos3 da33b8786293dad40307e4182bb791add1e89172; \
    build buzz NESTLab/Buzz 6a9a51f9b658b76fc995152546d4b625e74abb6d; \
    build kheperaiv ilpincy/argos3-kheperaiv 7807c3b71e13256c915dcc909707fee50a179273

WORKDIR /collective_perception
COPY collective_perception_dynamic collective_perception_dynamic
# Catch2 is a git submodule (commit recorded by the repository)
RUN mkdir -p collective_perception_dynamic/extern/Catch2 \
    && curl -fsSL https://github.com/catchorg/Catch2/archive/97c48e0c343d26d50764fafdc90b1e630fbd10ce.tar.gz \
      | tar xz -C collective_perception_dynamic/extern/Catch2 --strip-components=1
RUN cd collective_perception_dynamic && mkdir -p build build_debug \
    && cd build && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j"$JOBS" \
    && cd ../build_debug && cmake -DCMAKE_BUILD_TYPE=Debug .. && make -j"$JOBS" tests test_custom_beta_cdf_gsl

# Python 3.8 and graph-tool from conda-forge: the apt repository used by the authors' recipe
# (downloads.skewed.de, focal) is signed with a key that its owner has revoked. Keep 2.45: price_network() of 2.55 to
# 2.80 (the newest version in that repository) gives hubs of ~60 links in 100 robots instead of ~19
RUN curl -fsSL -o /usr/local/bin/micromamba \
      https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64 \
    && echo "cdf5a2e18d213617b6c5c32d8763b4e8fc05f8173b4f4017997683cb984357eb  /usr/local/bin/micromamba" | sha256sum -c - \
    && chmod +x /usr/local/bin/micromamba \
    && micromamba create -y -q -r /opt/mamba -p /opt/env -c conda-forge --strict-channel-priority \
      python=3.8 graph-tool-base=2.45 numpy=1.22.3 scipy=1.10.0 pip \
    && rm -rf /opt/mamba/pkgs
ENV PATH=/opt/env/bin:$PATH
COPY collective_perception_static/requirements.txt /tmp/requirements.txt
# setuptools of the era: newer ones do not work with the pinned packaging 21.3
RUN pip install --no-cache-dir "setuptools==65.5.1" -r /tmp/requirements.txt

COPY . .
RUN pip install --no-cache-dir --no-deps ./collective_perception_static

RUN apt-get update && apt-get install -y --no-install-recommends libjemalloc2 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1001 demo
USER demo
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
CMD ["python3", "docker/demo.py"]
