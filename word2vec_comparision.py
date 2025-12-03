import pickle
import numpy as np
from SchoolProjects.NLP.project import word2vec
import gensim
from gensim.models import Word2Vec
import gensim.downloader as api

class WordRepresentation:
    def __init__(self):
        self.input_embedding = np.zeros((300, 1))
        self.output_embedding = np.zeros((300, 1))



# HANDMADE REPRESENTATION -----------------------------------------------------
# faster, better on small corpus (text8 is a small corpus (~17 mil tokens) for reference)
with open("word2vecCBOW.pkl", "rb") as f:
    word_embeddings_cbow = pickle.load(f)
print("HANDMADE CBOW")
print("king vs queen score: {}".format(word2vec.word_similarity(word_embeddings_cbow, "king", "queen")))
print("man vs woman score: {}".format(word2vec.word_similarity(word_embeddings_cbow, "man", "woman")))
print("king vs man score: {}".format(word2vec.word_similarity(word_embeddings_cbow, "king", "man")))
print("king vs woman score: {}".format(word2vec.word_similarity(word_embeddings_cbow, "king", "woman")))
print()
# slower, better on large corpus
with open("word2vecSKIPGRAM.pkl", "rb") as f:
    word_embeddings_skip_gram = pickle.load(f)
print("HANDMADE SKIPGRAM")
print("king vs queen score: {}".format(word2vec.word_similarity(word_embeddings_skip_gram, "king", "queen")))
print("man vs woman score: {}".format(word2vec.word_similarity(word_embeddings_skip_gram, "man", "woman")))
print("king vs man score: {}".format(word2vec.word_similarity(word_embeddings_skip_gram, "king", "man")))
print("king vs woman score: {}".format(word2vec.word_similarity(word_embeddings_skip_gram, "king", "woman")))
print()




# this takes about a minute to run
# PREMADE REPRESENTATION -----------------------------------------------------
dataset = api.load("text8")
corpus = list(dataset)
cbow = Word2Vec(sentences=corpus,
                vector_size=300,
                window=5,
                min_count=5,
                sg=0,
                hs=0,
                negative=5,
                ns_exponent=.75,
                sample=1e-5,
                alpha=.05,
                min_alpha= .05 * .0001,
                workers=10,
                epochs=7,
                seed=21)
skipgram = Word2Vec(sentences=corpus,
                vector_size=300,
                window=5,
                min_count=5,
                sg=1,
                hs=0,
                negative=5,
                ns_exponent=.75,
                sample=1e-5,
                alpha=.025,
                min_alpha=.025 * .0001,
                workers=10,
                epochs=7,
                seed=21)

print("\n\n")
print("EXISTING CBOW")
print("king vs queen score: {}".format(cbow.wv.similarity("king", "queen")))
print("man vs woman score: {}".format(cbow.wv.similarity("man", "woman")))
print("king vs man score: {}".format(cbow.wv.similarity("king", "man")))
print("king vs woman score: {}".format(cbow.wv.similarity("king", "woman")))
print()
print("EXISTING SKIPGRAM")
print("king vs queen score: {}".format(skipgram.wv.similarity("king", "queen")))
print("man vs woman score: {}".format(skipgram.wv.similarity("man", "woman")))
print("king vs man score: {}".format(skipgram.wv.similarity("king", "man")))
print("king vs woman score: {}".format(skipgram.wv.similarity("king", "woman")))
print()








