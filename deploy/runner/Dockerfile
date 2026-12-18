FROM python:3.12-slim AS runner-base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
COPY requirements.txt requirements.gpu.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY manage.py LICENSE NOTICE VERSION ./
COPY modelanvil ./modelanvil
COPY contracts ./contracts
COPY catalog ./catalog
COPY deploy/runner/entrypoint.sh /usr/local/bin/modelanvil-runner-entrypoint
RUN chmod +x /usr/local/bin/modelanvil-runner-entrypoint \
    && groupadd --gid 10001 modelanvil \
    && useradd --uid 10001 --gid 10001 --no-create-home modelanvil \
    && mkdir -p /app/storage/artifacts \
    && chown -R modelanvil:modelanvil /app/storage \
    && chmod -R a+rX /app

FROM runner-base AS runner
ARG MODELANVIL_BUILD_REVISION
ENV MODELANVIL_BUILD_REVISION=$MODELANVIL_BUILD_REVISION
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/modelanvil-runner-entrypoint"]

FROM runner-base AS runner-gpu
ARG MODELANVIL_BUILD_REVISION
ENV MODELANVIL_BUILD_REVISION=$MODELANVIL_BUILD_REVISION
RUN pip install --no-cache-dir -r requirements.gpu.txt
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/modelanvil-runner-entrypoint"]
