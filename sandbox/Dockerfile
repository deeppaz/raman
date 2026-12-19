# Sandbox image for the instance. Pin the digest in Session 4a, when Docker Hub
# is reachable: FROM python:3.13-slim@sha256:<digest>
FROM python:3.13-slim
RUN rm -rf /usr/local/lib/python3.13/site-packages/* /usr/local/lib/python3.13/test
COPY runner.py typed.py /sandbox/
ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
WORKDIR /tmp
