#!/usr/bin/env python3
"""
Real-Time Packet Anomaly Detection - TFLite & Legacy TF Support
"""

import subprocess
import json
import sys
import os
import argparse
import numpy as np
import binascii
import math
from collections import deque
from time import time
from datetime import datetime
import tensorflow as tf

# Handle compatibility for older TensorFlow versions
try:
    # TF 2.13+
    register_serializable = tf.keras.saving.register_keras_serializable
except AttributeError:
    # TF < 2.13
    register_serializable = tf.keras.utils.register_keras_serializable

from tensorflow import keras
from tensorflow.keras import layers, Model

# === FIXED FEATURE LIST ===
FIXED_FEATURE_LIST = [
    'inter_arrival_time', 'protocol_number', 'ip_total_length',
    'ip_header_length', 'payload_length', 'ttl', 'df_flag',
    'mf_flag', 'fragment_offset', 'byte0', 'byte1', 'byte2',
    'byte3', 'byte4', 'byte5', 'byte6', 'byte7', 'byte8',
    'byte9', 'byte10', 'byte11', 'byte12', 'byte13', 'byte14',
    'byte15', 'payload_entropy', 'payload_mean', 'payload_std'
]

# === CUSTOM LAYERS (Only needed if loading .keras/.h5) ===
@register_serializable()
class MemoryTokenLayer(layers.Layer):
    def __init__(self, num_tokens, token_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens, self.token_dim, self.dropout_rate = num_tokens, token_dim, dropout_rate
        self.memory_tokens = self.add_weight(name="memory_tokens", shape=(1, num_tokens, token_dim), initializer="glorot_uniform", trainable=True)
        self.memory_attention = layers.MultiHeadAttention(num_heads=4, key_dim=token_dim // 4, dropout=dropout_rate)
        self.memory_gate = layers.Dense(1, activation='sigmoid')
        self.memory_norm = layers.LayerNormalization(epsilon=1e-6)
    def call(self, x, training=False):
        batch_size = tf.shape(x)[0]
        memory = tf.tile(self.memory_tokens, [batch_size, 1, 1])
        memory_update = self.memory_attention(memory, x)
        gate = self.memory_gate(memory_update)
        memory = memory * (1 - gate) + memory_update * gate
        if training: memory = layers.Dropout(self.dropout_rate)(memory, training=training)
        memory = self.memory_norm(memory)
        return tf.concat([memory, x], axis=1), memory
    def get_config(self):
        config = super().get_config()
        config.update({'num_tokens': self.num_tokens, 'token_dim': self.token_dim, 'dropout_rate': self.dropout_rate})
        return config

@register_serializable()
class FeatureEmbedding(layers.Layer):
    def __init__(self, num_features=28, embedding_dim=8, **kwargs):
        super().__init__(**kwargs)
        self.num_features, self.embedding_dim = num_features, embedding_dim
        self.feature_embedders = [layers.Dense(embedding_dim, activation='relu') for i in range(num_features)]
    def call(self, x):
        return tf.concat([self.feature_embedders[i](x[:, :, i:i+1]) for i in range(self.num_features)], axis=-1)
    def get_config(self):
        config = super().get_config()
        config.update({'num_features': self.num_features, 'embedding_dim': self.embedding_dim})
        return config

@register_serializable()
class PositionalEncoding(layers.Layer):
    def __init__(self, window_size, d_model, **kwargs):
        super().__init__(**kwargs)
        self.window_size, self.d_model = window_size, d_model
        self.pos_embedding = layers.Embedding(input_dim=window_size + 32, output_dim=d_model)
    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[1], delta=1)
        return x + self.pos_embedding(positions)
    def get_config(self):
        config = super().get_config()
        config.update({'window_size': self.window_size, 'd_model': self.d_model})
        return config

# === HELPERS ===
def entropy_fast(data):
    if not data: return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    n = len(data)
    nonzero = counts[counts > 0]
    probs = nonzero / n
    return -np.sum(probs * np.log2(probs))

def get_val(layers, keys, default=0):
    for key in keys:
        val = layers.get(key)
        if val is not None:
            if isinstance(val, list): return val[0]
            return val
    return default

class FeatureExtractor:
    def __init__(self): self.packet_count = 0
    def extract_features(self, packet):
        try:
            layers = packet.get('layers', packet.get('_source', {}).get('layers', {}))
            frame = layers.get('frame', {})
            ip = layers.get('ip', layers.get('ipv6', {}))
            if not ip: return None

            proto = int(get_val(ip, ['ip.proto', 'ipv6.nxt'], 0))
            ip_len = int(get_val(ip, ['ip.len', 'ipv6.plen'], 0))

            full_ip_payload = b""
            bytes_features = [-1] * 16
            frame_raw = layers.get('frame_raw')
            if frame_raw:
                raw_bytes = binascii.unhexlify(frame_raw[0] if isinstance(frame_raw, list) else frame_raw)
                offset = 14 + int(get_val(ip, ['ip.hdr_len'], 20))
                full_ip_payload = raw_bytes[offset:]
                for i in range(min(16, len(full_ip_payload))):
                    bytes_features[i] = full_ip_payload[i]

            entropy = entropy_fast(full_ip_payload)
            mean = np.mean(np.frombuffer(full_ip_payload, dtype=np.uint8)) if full_ip_payload else 0.0
            std = np.std(np.frombuffer(full_ip_payload, dtype=np.uint8)) if full_ip_payload else 0.0

            return {
                'inter_arrival_time': float(frame.get('frame.time_delta', [0])[0]),
                'protocol_number': proto,
                'ip_total_length': ip_len,
                'ip_header_length': int(get_val(ip, ['ip.hdr_len'], 20)),
                'payload_length': len(full_ip_payload),
                'ttl': int(get_val(ip, ['ip.ttl', 'ipv6.hlim'], 0)),
                'df_flag': int(get_val(ip, ['ip.flags.df'], 0)),
                'mf_flag': int(get_val(ip, ['ip.flags.mf'], 0)),
                'fragment_offset': int(get_val(ip, ['ip.frag_offset'], 0)),
                **{f'byte{i}': bytes_features[i] for i in range(16)},
                'payload_entropy': float(entropy),
                'payload_mean': float(mean),
                'payload_std': float(std)
            }
        except Exception: return None

class Preprocessor:
    def __init__(self):
        self.mean, self.std = None, None
        self.initialized = False

    def preprocess_window(self, window):
        X = np.array([[pkt[feat] for feat in FIXED_FEATURE_LIST] for pkt in window], dtype=np.float32)
        if not self.initialized:
            self.mean, self.std = np.mean(X, axis=0), np.std(X, axis=0)
            self.std[self.std == 0] = 1.0
            self.initialized = True
        return (X - self.mean) / (self.std + 1e-6)

# === MAIN DETECTOR CLASS ===
class RealtimeDetector:
    def __init__(self, model_path, window_size=300, overlap=30, interfaces=['en0']):
        self.window_size, self.stride = window_size, window_size - overlap
        self.extractor, self.preprocessor = FeatureExtractor(), Preprocessor()
        self.window = deque(maxlen=window_size)
        self.packets_processed, self.anomalies_detected = 0, 0
        self.start_time = time()
        self.prediction_history = []
        self.model_type = 'keras' # default

        print(f"Loading model: {model_path}...")

        # === TFLITE VS KERAS LOADING LOGIC ===
        if model_path.endswith('.tflite'):
            self.model_type = 'tflite'
            try:
                self.interpreter = tf.lite.Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print("✓ TFLite Model Loaded Successfully")
            except Exception as e:
                print(f"✗ TFLite Load Error: {e}")
                sys.exit(1)
        else:
            self.model = tf.keras.models.load_model(model_path, custom_objects={
                'MemoryTokenLayer': MemoryTokenLayer, 'FeatureEmbedding': FeatureEmbedding, 'PositionalEncoding': PositionalEncoding
            })

        self.interfaces = interfaces

    def run_inference(self, window):
        X = self.preprocessor.preprocess_window(window)
        X_batch = np.expand_dims(X, axis=0) # Shape: (1, 300, 28)

        if self.model_type == 'tflite':
            # TFLite Inference
            self.interpreter.set_tensor(self.input_details[0]['index'], X_batch)
            self.interpreter.invoke()
            logits = self.interpreter.get_tensor(self.output_details[0]['index'])
        else:
            # Keras Inference
            logits = self.model.predict(X_batch, verbose=0)

        # Softmax conversion
        probs = tf.nn.softmax(logits).numpy()[0]
        return probs[1] > 0.5, probs[1]

    def run(self):
        # NOTE: On Mac use 'en0' or 'bridge100'. On Linux use 'eth0' or 'wlan0'.
        cmd = ["sudo", "tshark", "-l", "-T", "ek", "-J", "frame ip ipv6", "-x"]
        for i in self.interfaces: cmd.extend(["-i", i])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)

        print(f"Starting capture... Window Size: {self.window_size}")

        try:
            for line in proc.stdout:
                try: packet = json.loads(line)
                except: continue

                features = self.extractor.extract_features(packet)
                if not features: continue

                self.window.append(features)
                self.packets_processed += 1

                if len(self.window) == self.window_size:
                    is_anomaly, conf = self.run_inference(list(self.window))

                    # === SAVE PREDICTION ===
                    timestamp = datetime.now().strftime('%H:%M:%S')
                    record = {
                        "time": timestamp,
                        "packet_idx": self.packets_processed,
                        "anomaly_score": float(conf),
                        "is_anomaly": bool(is_anomaly)
                    }
                    self.prediction_history.append(record)

                    if is_anomaly:
                        self.anomalies_detected += 1
                        print(f"\n🚨 ANOMALY! Conf: {conf:.4f} | Time: {timestamp}")

                    # Slide window
                    for _ in range(self.stride): self.window.popleft()

                if self.packets_processed % 50 == 0:
                    print(f"\rProcessed: {self.packets_processed} | Anomalies: {self.anomalies_detected}", end="")

        except KeyboardInterrupt:
            print("\n\nStopping capture...")
        finally:
            if 'proc' in locals():
                proc.terminate()
            # === PRINT JSON FOR COPY-PASTING ===
            print("\n" + "="*60)
            print("COPY THE JSON LIST BELOW FOR GRAPHING:")
            print("="*60)
            print(json.dumps(self.prediction_history, indent=None))
            print("="*60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--interface', default='en0')
    args = parser.parse_args()

    detector = RealtimeDetector(args.model, interfaces=[args.interface])
    detector.run()