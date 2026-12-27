
# Day 15 – Real-Time Cyber-Anomaly Detection Pipeline

## Project Overview

In Day 15 of the Real-Time Cyber-Attack Detection MLOps Series, we build a real-time cyber-anomaly detection pipeline using Python and our existing KServe model.

In the previous days, we developed and deployed the machine learning model, automated the CI/CD workflow, integrated Kubeflow Pipelines, and tracked model execution using MLflow.

Now, we connect these existing components to a continuous event-processing application.

The application generates synthetic network events, validates incoming records, prepares the required model features, and sends prediction requests to the existing KServe inference endpoint.

The prediction results are then displayed alongside live processing statistics.

## Project Objectives

- Generate synthetic network traffic events continuously.
- Implement a producer-consumer processing architecture.
- Validate incoming network event records.
- Maintain the same feature contract used during model training.
- Send incoming events to the existing KServe inference endpoint.
- Receive NORMAL and ANOMALY predictions.
- Handle invalid events and inference API failures.
- Track processed events, detected anomalies, and failed requests.
- Measure processing latency and throughput.

## Project Structure

```text
Day 15/
│
├── config.py
├── event_pipeline.py
├── main.py
├── requirements.txt
├── README.md
└── commands.txt
```

## Technology Stack

- Python
- Requests
- Python Threading
- Python Queue
- Docker Desktop
- Kubernetes
- kind
- KServe

## Existing Model Integration

Day 15 reuses the existing cyber-attack detection model deployed through KServe.

InferenceService:

`cyber-attack-model`

The application communicates with the existing model through its prediction API.

No new model training or model deployment is required for this project.

## Model Input Features

The application uses the following five features:

1. destination_port
2. bytes_transferred
3. connection_count
4. failed_logins
5. api_requests_per_minute

These feature names must remain consistent with the existing model input contract.

## Application Architecture

The application follows a producer-consumer architecture.

### 1. Event Producer

Generates synthetic network events at configured intervals.

### 2. Event Queue

Temporarily stores generated events and passes them to the consumer.

### 3. Event Consumer

Retrieves events from the queue and processes them.

### 4. Event Validation

Checks whether incoming events contain valid feature values.

### 5. KServe Inference

Sends valid network events to the existing deployed model and receives predictions.

### 6. Statistics

Displays processing information, including:

- Total generated events
- Successfully processed events
- Normal predictions
- Anomaly predictions
- Invalid events
- Inference failures
- Average inference latency
- Processing throughput

## Prerequisites

Before running Day 15, make sure the following are available:

- Python 3.11 or a compatible Python version.
- Docker Desktop.
- A running kind Kubernetes cluster.
- The existing KServe deployment.
- The cyber-attack detection InferenceService.
- Access to the KServe prediction endpoint.

Verify the Kubernetes context:

```bash
kubectl config current-context
```

Check the existing InferenceService:

```bash
kubectl get inferenceservice cyber-attack-model -n kubeflow-user-example-com
```

The InferenceService should be ready before starting the application.

## Installation

Navigate to the Day 15 directory:

```bash
cd "Day 15"
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it in Git Bash:

```bash
source venv/Scripts/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Start the existing KServe predictor port-forward using the same working configuration from the previous KServe demonstration.

Then configure the inference endpoint in `config.py`.

Start the application:

```bash
python main.py
```

The application will generate network events, process them, request predictions from KServe, and display the results.

## Error Handling

The application is designed to handle:

- Missing or invalid event features.
- Invalid feature values.
- Inference request timeouts.
- KServe API errors.
- Connection failures.

An individual failed event should not terminate the entire event-processing application.

## Performance Measurements

Day 15 measures:

- Number of events processed.
- Number of anomalies detected.
- Number of invalid events.
- Number of inference failures.
- Average inference latency.
- Event-processing throughput.

These measurements describe the performance of this local demonstration. They should not be interpreted as hard real-time guarantees.

## Important Notes

- This project reuses the existing deployed KServe model.
- The model feature contract must remain unchanged.
- Kafka is not required for this local implementation.
- The Python queue provides the initial producer-consumer mechanism.
- Prometheus and Grafana monitoring will be introduced in Day 16.
- Existing Day 10–14 project files are not modified by this project.

## Expected Outcome

At the end of Day 15, we will have a working local real-time cyber-anomaly detection application.

The application will continuously generate network events, send valid events to the deployed KServe model, display predictions, and report processing statistics.

## Next Episode – Day 16

In Day 16, we will extend this application with Prometheus and Grafana.

We will expose application metrics, collect them using Prometheus, and build Grafana dashboards to monitor event throughput, inference latency, prediction counts, and application failures.

This will take our real-time cyber-anomaly detection pipeline one step closer to a complete monitoring solution.
