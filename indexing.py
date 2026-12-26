import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

ROOT = Path(__file__).parent
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
torch.set_num_threads(4)


def read_chunks():
    return json.loads((ROOT/'corpus.json').read_text('utf8'))


if __name__ == '__main__':
    encoder = SentenceTransformer(MODEL, device='cpu')
    passages = [f"{c['topic']} / {c['section']} {c['text']}" for c in read_chunks()]
    vectors = encoder.encode(passages, normalize_embeddings=True, batch_size=16)
    np.save(ROOT/'vectors.npy',vectors)
    print(vectors.shape)
