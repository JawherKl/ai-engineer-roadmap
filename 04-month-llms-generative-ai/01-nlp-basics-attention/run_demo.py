from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenization import VocabularyTokenizer
from bpe_tokenizer import CharacterBPE
from embeddings import TokenAndPositionEmbedding
from attention import MultiHeadAttention
import torch

corpus = ["attention connects tokens", "language models learn representations", "tokens become contextual vectors"]
tok = VocabularyTokenizer().fit(corpus)
ids = tok.encode("attention connects unknown tokens", add_bos=True, add_eos=True)
print("Vocabulary:", tok.id_to_token)
print("Encoded:", ids)
print("Decoded:", tok.decode(ids))
print("Padded:", tok.pad([ids, tok.encode("language models")]))
bpe = CharacterBPE(12).fit(corpus)
print("BPE pieces:", bpe.encode("attention models"))

x = torch.randint(0, tok.vocab_size, (2, 5))
embed = TokenAndPositionEmbedding(tok.vocab_size, 32, 16)
features = embed(x)
attn = MultiHeadAttention(32, 4)
out, weights = attn(features, causal=True)
print("Embedding/output/weights:", tuple(features.shape), tuple(out.shape), tuple(weights.shape))
