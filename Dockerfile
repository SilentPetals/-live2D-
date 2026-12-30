# Stage 1: Download & integrity-verify offline MediaPipe + 1-Euro Filter assets
FROM python:3.12-slim AS vendor-builder

WORKDIR /app
COPY live2d_hakimi/scripts/fetch_stage4_vendor.py /app/live2d_hakimi/scripts/fetch_stage4_vendor.py
RUN python3 /app/live2d_hakimi/scripts/fetch_stage4_vendor.py

# Stage 2: Minimal static Nginx image compatible with Google Cloud Run / Antigravity Apps
FROM nginx:1.27-alpine

ENV PORT=8080 \
    NGINX_ENVSUBST_FILTER=^PORT$

COPY deploy/nginx.conf.template /etc/nginx/templates/default.conf.template

# Copy only runtime frontend & Live2D assets (excludes raw/preview/local scripts)
COPY live2d_hakimi/studio/ /usr/share/nginx/html/studio/
COPY --from=vendor-builder /app/live2d_hakimi/studio/vendor/ /usr/share/nginx/html/studio/vendor/
COPY live2d_hakimi/assets/layers_meta.json /usr/share/nginx/html/assets/layers_meta.json
COPY live2d_hakimi/assets/layers/ /usr/share/nginx/html/assets/layers/
COPY live2d_hakimi/assets/hands/ /usr/share/nginx/html/assets/hands/

EXPOSE 8080
