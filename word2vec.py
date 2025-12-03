import pickle
import numpy as np
import random
import math
from tqdm import tqdm

import gensim.downloader as api
dataset = api.load("text8")

# CBOW: Faster, smoother embeddings, good for small datasets
# Skip-Gram: Better on rare words, higher-quality embeddings


LR_INITIAL_CBOW = .05
LR_MIN_CBOW = LR_INITIAL_CBOW * .0001
LR_INITIAL_SKIP_GRAM = .025
LR_MIN_SKIP_GRAM = LR_INITIAL_SKIP_GRAM * .0001

# input embedding: when a word is in the context
# output embedding: when a word is being predicted
# need a vector to use the word in a prediction and to predict the word
# different vectors allow for different meanings of context of a word
# keep input embeddings only after training
class WordRepresentation:
    def __init__(self):
        self.input_embedding = np.random.uniform(-.01, .01, (300, 1))
        self.output_embedding = np.random.uniform(-.01, .01, (300, 1))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# predict center word from context
def cbow(word_probabilities, word_list, word_embeddings, context, center_word, num_random_samples, lr):
    # make context vector from average of context words
    avg_embedding = np.zeros((300, 1))
    for word in context:
        avg_embedding += word_embeddings[word].input_embedding
    if len(context) > 0:
        avg_embedding /= len(context)

    # find similarity between the center word and the context word embedding average and plot loss
    context_to_center_similarity = sigmoid(np.dot(word_embeddings[center_word].output_embedding.T, avg_embedding).item())
    pos_loss = -1 * math.log(context_to_center_similarity)

    # build context gradient by comparing its similarity to the center word (should be high) and
    # to each negative sample (should be low)
    center_grad = (context_to_center_similarity - 1) * avg_embedding
    context_grad = (context_to_center_similarity - 1) * word_embeddings[center_word].output_embedding

    # update center word output embedding values
    word_embeddings[center_word].output_embedding -= lr * center_grad

    neg_loss = np.float64(0.0)
    negative_samples = get_negative_samples(word_probabilities, word_list, num_random_samples)
    for sample in negative_samples:
        # find similarity between the negative sample and the context word embedding average and plot loss
        context_to_negative_similarity = sigmoid(np.dot(word_embeddings[sample].output_embedding.T, avg_embedding).item())
        neg_loss += -1 * math.log(1 - context_to_negative_similarity)

        # build context gradient by comparing the average context embedding to each negative sample
        context_grad += context_to_negative_similarity * word_embeddings[sample].output_embedding

        # update negative sample output embedding values
        neg_grad = context_to_negative_similarity * avg_embedding
        word_embeddings[sample].output_embedding -= lr * neg_grad

    # since average word embedding is used from context vector, split evenly among all context words
    context_grad = context_grad / len(context)
    for word in context:
        word_embeddings[word].input_embedding -= lr * context_grad

    loss = pos_loss + neg_loss
    return loss

# predict context from center word
def skip_gram(word_probabilities, word_list, word_embeddings, context, center_word, num_random_samples, lr):
    pos_loss = np.float64(0.0)
    neg_loss = np.float64(0.0)
    for context_word in context:
        center_grad = np.zeros((300, 1))
        context_word_original = word_embeddings[context_word].output_embedding.copy()
        negative_samples = get_negative_samples(word_probabilities, word_list, num_random_samples)
        for sample in negative_samples:
            negative_to_center_similarity = sigmoid(np.dot(word_embeddings[sample].output_embedding.T, word_embeddings[center_word].input_embedding).item())
            neg_loss += -1 * np.log(1 - negative_to_center_similarity)

            center_grad += negative_to_center_similarity * word_embeddings[sample].output_embedding

            neg_grad = negative_to_center_similarity * word_embeddings[center_word].input_embedding
            word_embeddings[sample].output_embedding -= lr * neg_grad

        context_word_to_center_similarity = sigmoid(np.dot(word_embeddings[context_word].output_embedding.T, word_embeddings[center_word].input_embedding).item())
        pos_loss += -1 * np.log(context_word_to_center_similarity)
        context_grad = (context_word_to_center_similarity - 1) * word_embeddings[center_word].input_embedding
        word_embeddings[context_word].output_embedding -= lr * context_grad

        center_grad += (context_word_to_center_similarity - 1) * context_word_original
        word_embeddings[center_word].input_embedding -= lr * center_grad

    loss = pos_loss + neg_loss
    return loss

# window size refers to maximum length forwards or backwards context will build
def get_context(center_word, sentence, window_size):
    if center_word - window_size >= 0:
        start_ind = sentence[center_word-window_size:center_word]
    else:  # if center_word - span < 0:
        start_ind = sentence[0:center_word]
    if center_word + window_size + 1 <= len(sentence)-1:
        end_ind = sentence[center_word+1:center_word+window_size+1]
    else:
        end_ind = sentence[center_word+1:len(sentence)-1+1]
    context = start_ind + end_ind
    #print("center word: {} --> context: {}".format(sentence[center_word], context))
    return context

# intended feature that the same word, context word, or center word can be sampled twice
# to emulate true distribution of language
def get_negative_samples(word_prob, word_list, num_random_samples):
    negative_samples = []
    prob = np.random.random(size=num_random_samples)
    rand_inds = np.searchsorted(word_prob, prob)
    for ind in rand_inds:
        negative_samples.append(word_list[ind])
    return negative_samples

def train(corpus, word_probabilities, word_list, word_embeddings, total_words, mode="cbow", max_window_size=5, num_random_samples=5, epochs=5):
    current_word = 0
    total_words *= epochs
    for epoch in range(epochs):
        for i in tqdm(range(len(corpus))):
            for center_word in range(len(corpus[i])):
                window_size = random.randint(1, max_window_size)
                context = get_context(center_word, corpus[i], window_size)
                if len(context) == 0:
                    continue
                if mode == "cbow":
                    alpha = LR_INITIAL_CBOW * (1 - current_word/total_words)
                    if alpha < LR_MIN_CBOW:
                        alpha = LR_MIN_CBOW
                    cbow(word_probabilities, word_list, word_embeddings, context, corpus[i][center_word], num_random_samples, alpha)
                elif mode == "skip_gram":
                    alpha = LR_INITIAL_SKIP_GRAM * (1 - current_word/total_words)
                    if alpha < LR_MIN_SKIP_GRAM:
                        alpha = LR_MIN_SKIP_GRAM
                    skip_gram(word_probabilities, word_list, word_embeddings, context, corpus[i][center_word], num_random_samples, alpha)
                else:
                    print("Unknown mode: {}. Use 'cbow' or 'skip_gram'".format(mode))
                    exit(1)
                current_word += 1

def word_similarity(word_embeddings, word1, word2):
    vec1 = word_embeddings[word1].input_embedding
    vec2 = word_embeddings[word2].input_embedding
    return np.dot(vec1.T, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def initialize(corpus, min_count=5):
    word_probabilities = dict()
    word_embeddings = dict()
    word_count = 0
    # get word counts
    for i in range(len(corpus)):
        for j in range(len(corpus[i])):
            corpus[i][j] = corpus[i][j].lower()
            word = corpus[i][j]
            if word not in word_probabilities:
                word_probabilities[word] = 1
            else:
                word_probabilities[word] += 1

    allowed_words = []
    for i in range(len(corpus)):
        allowed_row = []
        for j in range(len(corpus[i])):
            if word_probabilities[corpus[i][j]] >= min_count:
                allowed_row.append(corpus[i][j])
        allowed_words.append(allowed_row)
    allowed_words_dict = dict()
    for i in range(len(allowed_words)):
        for j in range(len(allowed_words[i])):
            allowed_words_dict[allowed_words[i][j]] = word_probabilities[allowed_words[i][j]]
            if allowed_words[i][j] not in word_embeddings:
                word_embeddings[allowed_words[i][j]] = WordRepresentation()
            word_count += 1

    # delete tokens from corpus (more common a word, higher chance a token of it is deleted)
    updated_corpus = []
    total_words = 0
    for i in range(len(allowed_words)):
        l = []
        for j in range(len(allowed_words[i])):
            word = allowed_words[i][j]
            prob = random.random()
            if prob < max(0.0, (1 - math.sqrt((1e-5 / (allowed_words_dict[word] / word_count))))):
                continue
            l.append(word)
            total_words += 1
        updated_corpus.append(l)

    # set up negative sampling words. high freq words given less chance, low freq words given more chance
    norm = 0
    for key, val in allowed_words_dict.items():
        norm += val ** (3/4)
    word_list = []
    word_prob = np.zeros(len(allowed_words_dict))
    ind = 0
    for key, val in allowed_words_dict.items():
        word_prob[ind] = (val ** (3/4)) / norm
        word_list.append(key)
        ind += 1
    prob_dist = np.cumsum(word_prob)
    prob_dist[-1] = 1.0
    return updated_corpus, prob_dist, word_list, word_embeddings, total_words




if __name__ == "__main__":

    # corpus = [
    #     ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"],
    #     ["Do", "you", "ever", "feel", "like", "a", "plastic", "bag"]
    # ]
    corpus = list(dataset)

    # CBOW embeddings
    updated_corpus, prob_dist, word_list, word_embeddings, total_words = initialize(corpus, 5)
    train(updated_corpus, prob_dist, word_list, word_embeddings, total_words, mode="cbow", max_window_size=5, num_random_samples=5, epochs=7)
    with open("word2vecCBOW.pkl", "wb") as f:
        pickle.dump(word_embeddings, f)


    # SKIP GRAM embeddings
    updated_corpus, prob_dist, word_list, word_embeddings, total_words = initialize(corpus, 5)
    train(updated_corpus, prob_dist, word_list, word_embeddings, total_words, mode="skip_gram", max_window_size=5, num_random_samples=5, epochs=7)
    with open("word2vecSKIPGRAM.pkl", "wb") as f:
        pickle.dump(word_embeddings, f)

    print("EXECUTION FINISHED")