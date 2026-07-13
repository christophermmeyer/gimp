# GIMP LLM agent image.
#
# Bundles GIMP (headless) with the Python agent so plain-text image editing
# requests can be served from a single container.
FROM python:3.12-slim

# Install GIMP for headless image manipulation. --no-install-recommends keeps
# the image lean; GIMP still pulls in the Script-Fu console used in batch mode.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gimp \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and install the package.
COPY pyproject.toml ./
COPY gimp_agent ./gimp_agent
RUN pip install --no-cache-dir .

# Default working directories for user-provided input and generated output.
RUN mkdir -p /data/input /data/output
VOLUME ["/data"]

ENV GIMP_BINARY=gimp \
    PYTHONUNBUFFERED=1

# Show help by default; override with a prompt and --file at run time.
ENTRYPOINT ["gimp-agent"]
CMD ["--help"]
