
import queue
import threading
import time

import requests

from config import (
    TOTAL_EVENTS,
    EVENT_INTERVAL_SECONDS,
)

from event_pipeline import (
    generate_event,
    process_event,
)


# Small queue to demonstrate queue-full handling.
# The consumer is intentionally held until the first two
# events fill the queue.

DEMO_QUEUE_SIZE = 2

event_queue = queue.Queue(maxsize=DEMO_QUEUE_SIZE)

STOP_SIGNAL = object()

consumer_start = threading.Event()

stats = {
    "generated": 0,
    "processed": 0,
    "normal": 0,
    "anomaly": 0,
    "invalid": 0,
    "api_errors": 0,
    "timeouts": 0,
    "queue_failures": 0,
}

latencies = []

stats_lock = threading.Lock()


# --------------------------------------------------
# Producer
# --------------------------------------------------

def producer():

    print("\n[PRODUCER] Starting event generation...\n")

    for index in range(TOTAL_EVENTS):

        event = generate_event()


        # simulating failed scenario
        # if index == 9:
        #     event["features"].pop("failed_logins")

        event["event_id"] = f"DAY15-EVENT-{index + 1:02d}"

        # Inject controlled failure scenarios.
        if index == 4:
            event["features"].pop(
                "api_requests_per_minute"
            )
            print(
                "[FAULT INJECTION] "
                "Event 05: Missing feature"
            )

        elif index == 9:
            event["_demo_fault"] = "api_error"
            print(
                "[FAULT INJECTION] "
                "Event 10: Simulated API error"
            )

        elif index == 14:
            event["_demo_fault"] = "timeout"
            print(
                "[FAULT INJECTION] "
                "Event 15: Simulated request timeout"
            )

        with stats_lock:
            stats["generated"] += 1

        try:

            # The third event deliberately encounters
            # a full queue because the consumer has not
            # started consuming yet.
            if index == 2:

                event_queue.put_nowait(event)

            else:

                event_queue.put(event, timeout=2)

            print(
                f"[PRODUCER] "
                f"{index + 1}/{TOTAL_EVENTS} "
                f"Event created: {event['event_id']}"
            )

        except queue.Full:

            with stats_lock:
                stats["queue_failures"] += 1

            print(
                f"[QUEUE FULL] Event={event['event_id']} "
                "dropped because the queue is full."
            )

            # Release the consumer so processing continues.
            consumer_start.set()

        # Release the consumer after the initial
        # queue-full demonstration.
        if index == 2:
            consumer_start.set()

        time.sleep(EVENT_INTERVAL_SECONDS)

    # Ensure the consumer is released even if
    # the producer finishes unexpectedly early.
    consumer_start.set()

    # Send stop signal after all accepted events.
    event_queue.put(STOP_SIGNAL)

    print("\n[PRODUCER] Event generation completed.")


# --------------------------------------------------
# Consumer
# --------------------------------------------------

def consumer():

    print("[CONSUMER] Waiting for incoming events...\n")

    # Wait until the producer demonstrates queue-full.
    consumer_start.wait()

    while True:

        event = event_queue.get()

        try:

            if event is STOP_SIGNAL:
                break

            event_id = event.get("event_id", "unknown")

            try:

                fault = event.get("_demo_fault")

                # Controlled API failure demonstration.
                if fault == "api_error":

                    raise requests.exceptions.ConnectionError(
                        "DEMO: Simulated inference API unavailable"
                    )

                # Controlled timeout demonstration.
                if fault == "timeout":

                    raise requests.exceptions.Timeout(
                        "DEMO: Simulated inference request timeout"
                    )

                result = process_event(event)

                label = result["prediction"]

                with stats_lock:

                    stats["processed"] += 1

                    stats[label.lower()] += 1

                    latencies.append(
                        result["latency_ms"]
                    )

                print(
                    f"[PREDICTION] "
                    f"Event={result['event_id']} "
                    f"Result={label} "
                    f"Score={result['anomaly_score']} "
                    f"Latency={result['latency_ms']:.2f} ms"
                )

            except ValueError as exc:

                with stats_lock:
                    stats["invalid"] += 1

                print(
                    f"[INVALID EVENT] "
                    f"{event_id}: {exc}"
                )

            except requests.exceptions.Timeout as exc:

                with stats_lock:
                    stats["timeouts"] += 1

                print(
                    f"[TIMEOUT] Event={event_id}: {exc}"
                )

            except requests.exceptions.RequestException as exc:

                with stats_lock:
                    stats["api_errors"] += 1

                print(
                    f"[API ERROR] Event={event_id}: {exc}"
                )

            except Exception as exc:

                with stats_lock:
                    stats["api_errors"] += 1

                print(
                    f"[PROCESSING ERROR] "
                    f"Event={event_id}: {exc}"
                )

        finally:

            event_queue.task_done()


# --------------------------------------------------
# Summary
# --------------------------------------------------

def display_summary(duration):

    print("\n" + "=" * 58)

    print("REAL-TIME CYBER-ANOMALY DETECTION SUMMARY")

    print("=" * 58)

    with stats_lock:

        for key, value in stats.items():

            print(
                f"{key.replace('_', ' ').title():25}: {value}"
            )

        recorded_latencies = list(latencies)

        processed = stats["processed"]

    if recorded_latencies:

        average = (
            sum(recorded_latencies)
            / len(recorded_latencies)
        )

        print(
            f"Average latency          : {average:.2f} ms"
        )

        print(
            f"Minimum latency          : "
            f"{min(recorded_latencies):.2f} ms"
        )

        print(
            f"Maximum latency          : "
            f"{max(recorded_latencies):.2f} ms"
        )

    if duration > 0:

        throughput = processed / duration

        print(
            f"Total duration           : {duration:.2f} seconds"
        )

        print(
            f"Throughput               : {throughput:.2f} events/sec"
        )

    print("=" * 58)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("\nStarting Real-Time Cyber Detection Pipeline")

    print("\nDEMO MODE: Controlled fault injection enabled")

    start = time.perf_counter()

    consumer_thread = threading.Thread(
        target=consumer
    )

    producer_thread = threading.Thread(
        target=producer
    )

    consumer_thread.start()

    producer_thread.start()

    producer_thread.join()

    consumer_thread.join()

    duration = time.perf_counter() - start

    display_summary(duration)


if __name__ == "__main__":

    main()
