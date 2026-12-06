
# Use Python 3.11 for the isolated KServe serving environment.
FROM python:3.11-slim

# Set the application working directory.
WORKDIR /app

# Prevent unnecessary Python bytecode files.
ENV PYTHONDONTWRITEBYTECODE=1

# Display application logs immediately.
ENV PYTHONUNBUFFERED=1

# Configure the KServe model name.
ENV MODEL_NAME=cyber-attack-model

# Configure the KServe REST serving port.
ENV HTTP_PORT=8080

# Copy the container dependency list.
COPY requirements.txt .

# Install the pinned KServe and model dependencies.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the custom KServe application.
COPY app/ ./app/

# Copy the portable approved model parameters.
COPY artifacts/model/model_parameters.json ./artifacts/model/model_parameters.json

# Run the KServe model server as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER 10001

# Document the KServe REST serving port.
EXPOSE 8080

# Start the KServe model server.
CMD ["python", "-m", "app.main", "--model_name=cyber-attack-model", "--http_port=8080"]
