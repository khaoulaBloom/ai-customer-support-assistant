from gensim.models import Word2Vec
from pathlib import Path

project_root = Path.cwd()
if not (project_root / "models").exists() and (project_root.parent / "models").exists():
    project_root = project_root.parent

model = Word2Vec.load(str(project_root / "models/word2vec.model"))

print(model.wv.most_similar("payment"))
