# Multi-stage build for D2B FastAPI Backend

# Stage 0: Admin SPA build
FROM node:20-slim AS admin-ui-builder

WORKDIR /build
COPY admin-ui/package.json admin-ui/package-lock.json* ./admin-ui/
RUN cd admin-ui && npm ci --no-audit --no-fund
COPY admin-ui ./admin-ui
# vite.config.ts outputs to ../static/admin-ui relative to admin-ui/
RUN cd admin-ui && npm run build

# Stage 1: Builder
FROM python:3.11.2-slim AS builder

# Set working directory
WORKDIR /app

# Install system dependencies for building Python packages
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --user -r requirements.txt


# Stage 2: Runtime
FROM python:3.11.2-slim

# Set working directory
WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies from builder
COPY --from=builder /root/.local /root/.local

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY . .

# Copy the built admin SPA (gitignored locally, built in stage 0)
COPY --from=admin-ui-builder /build/static/admin-ui ./static/admin-ui

# Create necessary directories (will be populated at startup)
RUN mkdir -p uploads/profile_pictures keys

# Set permissions
RUN chmod +x startup.py

# Expose port (Railway will override with $PORT)
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT:-8000}/health')"

# Start application using startup script
CMD ["python", "startup.py"]
