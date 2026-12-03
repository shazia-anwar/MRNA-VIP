import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

VOCAB = ["A", "C", "G", "U"]
EMBED_DIM = 8

def create_embeddings():
    """Create embedding vectors for mRNA nucleotides."""
    embedding_table = {
        base: np.random.randn(EMBED_DIM)
        for base in VOCAB
    }
    return embedding_table

def encode_sequence(sequence, embedding_table):
    """Convert an mRNA sequence into embedding vectors."""
    sequence = sequence.upper().strip()
    
    if not 5 <= len(sequence) <= 50:
        raise ValueError("Sequence length must be between 5 and 50 characters.")
    
    invalid_bases = [base for base in sequence if base not in VOCAB]
    
    if invalid_bases:
        raise ValueError(f"Invalid nucleotide bases found: {invalid_bases}")
    
    return np.array([embedding_table[base] for base in sequence])

def softmax(x):
    """Convert attention scores into normalized weights."""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def self_attention(encoded):
    """Calculate scaled dot-product self-attention."""
    d_model = encoded.shape[1]
    d_k = EMBED_DIM
    
    W_Q = np.random.randn(d_model, d_k)
    W_K = np.random.randn(d_model, d_k)
    W_V = np.random.randn(d_model, d_k)
    
    Q = encoded @ W_Q
    K = encoded @ W_K
    V = encoded @ W_V
    
    attention_scores = (Q @ K.T) / np.sqrt(d_k)
    attention_weights = softmax(attention_scores)
    attention_output = attention_weights @ V
    
    return attention_output, attention_weights

def plot_attention_heatmap(attention_weights, sequence):
    """Save a heatmap of attention weights."""
    positions = [f"{base}-{i+1}" for i, base in enumerate(sequence)]
    
    plt.figure(figsize=(10, 8))
    plt.imshow(attention_weights, cmap="viridis", aspect="auto")
    plt.colorbar(label="Attention Weight")
    plt.title("Self-Attention Heatmap for mRNA Sequence")
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")
    plt.xticks(range(len(sequence)), positions)
    plt.yticks(range(len(sequence)), positions)
    plt.tight_layout()
    
    output_path = FIGURES_DIR / "attention_heatmap.png"
    plt.savefig(output_path)
    plt.close()
    
    print("Attention heatmap saved at:", output_path)

if __name__ == "__main__":
    sequence = "AUGCUAGCUA"
    
    embedding_table = create_embeddings()
    encoded = encode_sequence(sequence, embedding_table)
    
    attention_output, attention_weights = self_attention(encoded)
    
    print("Original sequence:", sequence)
    print("Encoded shape:", encoded.shape)
    print("Attention output shape:", attention_output.shape)
    print("Attention weights shape:", attention_weights.shape)
    print("Attention row sums:", attention_weights.sum(axis=1))
    
    plot_attention_heatmap(attention_weights, sequence)