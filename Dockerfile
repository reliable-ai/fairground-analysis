FROM python:3.13-slim

# Set meta information
# LABEL org.opencontainers.image.source="HIDDEN FOR REVIEW"
# LABEL org.opencontainers.image.description="HIDDEN FOR REVIEW"
# LABEL org.opencontainers.image.licenses="CC BY 4.0"

WORKDIR /app

# Install uv
RUN pip install uv

# Add the current directory contents into the container at /app
ADD . /app

# Install missing local packages
RUN uv sync

# Define environment variable
ENV MODE="full"

# Run multiverse_analysis.py when the container launches, passing the seed as an argument
CMD ["sh", "-c", "uv run -m multiversum --mode $MODE"]
