import time

from sentence_transformers import SentenceTransformer


def benchmark_devices(num_sentences=2000, batch_size=128, devices=["cpu", "mps"]):
    """
    Benchmark encoding time on different devices (CPU vs MPS/GPU).

    Args:
        num_sentences: Number of sentences to encode
        batch_size: Batch size for encoding
        devices: List of devices to test (e.g., ["cpu", "mps"])
    """
    sentences = ["test sentence"] * num_sentences

    for device in devices:
        model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=device
        )
        t0 = time.time()
        model.encode(sentences, batch_size=batch_size)
        elapsed = time.time() - t0
        print(f"{device}: {elapsed:.2f}s")


if __name__ == "__main__":
    # This code only runs when you execute the file directly
    benchmark_devices()
