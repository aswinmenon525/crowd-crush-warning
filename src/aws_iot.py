"""
AWS IoT Core publisher for the crowd risk pipeline.

The vision loop must never wait on the network: a crowd is densest exactly
when the uplink is worst, and the alert is computed locally regardless. So
all MQTT work happens on one background thread. The main loop only drops a
message into a small queue and carries on. If the queue is full (cloud
unreachable for a while) the OLDEST message is thrown away, because a stale
risk reading is worth less than the current one.

Connection: MQTT 3.1.1 over TLS on port 8883, mutual TLS with the Thing's
X.509 certificate. Uses the AWS IoT Device SDK for Python v2
(pip install awsiotsdk), which pulls in awscrt.
"""
import json
import os
import queue
import threading
import time


class AwsIotPublisher:
    def __init__(self, endpoint, cert, key, ca, client_id, topic,
                 max_queue=50, port=8883):
        # check the files up front: a wrong path is a setup mistake and
        # should stop the run, not fail silently in the background
        missing = [p for p in (cert, key, ca) if not os.path.isfile(p)]
        if missing:
            raise SystemExit("[aws] certificate file(s) not found: "
                             + ", ".join(missing))

        # import here so the rest of the pipeline runs without the SDK
        from awscrt import mqtt
        from awsiot import mqtt_connection_builder
        self._mqtt = mqtt
        self._builder = mqtt_connection_builder

        self.endpoint, self.port = endpoint, port
        self.cert, self.key, self.ca = cert, key, ca
        self.client_id, self.topic = client_id, topic

        self._q = queue.Queue(maxsize=max_queue)
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._conn = None
        self.sent = self.dropped = self.failed = 0

        self._thread = threading.Thread(target=self._run, name="aws-iot",
                                        daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # called from the vision loop - never blocks
    # ------------------------------------------------------------------

    def publish(self, msg):
        payload = json.dumps(msg)
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            try:
                self._q.get_nowait()          # discard the oldest reading
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(payload)
            except queue.Full:
                self.dropped += 1

    def close(self, timeout=3.0):
        # give queued messages a moment to go out, then disconnect
        end = time.time() + timeout
        while self._connected.is_set() and not self._q.empty() \
                and time.time() < end:
            time.sleep(0.05)
        self._stop.set()
        self._thread.join(timeout=timeout)
        if self._conn is not None:
            try:
                self._conn.disconnect().result(timeout=timeout)
            except Exception:
                pass
        print(f"[aws] sent {self.sent}, dropped {self.dropped}, "
              f"failed {self.failed}, left in queue {self._q.qsize()}")

    # ------------------------------------------------------------------
    # background thread
    # ------------------------------------------------------------------

    def _on_interrupted(self, connection, error, **kwargs):
        self._connected.clear()
        print(f"[aws] connection lost: {error}. SDK is reconnecting...")

    def _on_resumed(self, connection, return_code, session_present, **kwargs):
        print(f"[aws] connection resumed (rc={return_code})")
        self._connected.set()

    def _connect(self):
        self._conn = self._builder.mtls_from_path(
            endpoint=self.endpoint,
            port=self.port,
            cert_filepath=self.cert,
            pri_key_filepath=self.key,
            ca_filepath=self.ca,
            client_id=self.client_id,
            clean_session=False,
            keep_alive_secs=30,
            on_connection_interrupted=self._on_interrupted,
            on_connection_resumed=self._on_resumed,
            reconnect_min_timeout_secs=1,
            reconnect_max_timeout_secs=32,
        )
        self._conn.connect().result(timeout=15)
        self._connected.set()
        print(f"[aws] connected to {self.endpoint} as '{self.client_id}', "
              f"publishing to '{self.topic}'")

    def _run(self):
        # First connection. After this succeeds the SDK reconnects by
        # itself on drop-outs; if the very first attempt fails it does not,
        # so retry here with a growing back-off.
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self._connect()
                break
            except Exception as e:
                print(f"[aws] connect failed: {e}. retry in {backoff:.0f} s")
                self._conn = None
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 32.0)

        while not self._stop.is_set():
            # while offline, leave messages in the bounded queue
            if not self._connected.wait(timeout=0.5):
                continue
            try:
                payload = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                fut, _ = self._conn.publish(
                    topic=self.topic, payload=payload,
                    qos=self._mqtt.QoS.AT_LEAST_ONCE)
                fut.add_done_callback(self._on_published)
            except Exception as e:
                self.failed += 1
                print(f"[aws] publish error: {e}")

    def _on_published(self, fut):
        if fut.exception() is None:
            self.sent += 1
        else:
            self.failed += 1
