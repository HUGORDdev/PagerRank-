import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

        print(pages)
    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    N = len(corpus)
    probabilties = dict()
    for p in corpus:
        probabilties[p]=(1 -damping_factor)/N
    
    links = corpus[page]
    if links:
        for p in links:
            probabilties[p] += damping_factor/len(links)
    else:
        #si la page n'a pas de lien
        for p in corpus:
            probabilties[p] += damping_factor/ N

    return probabilties
            





def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    compteur = {page: 0 for page in corpus}
    pages = list(corpus.keys())
    page_aleatoire = random.choice(pages)  

    for i in range(n):
        compteur[page_aleatoire] += 1
        probs = transition_model(corpus, page_aleatoire, damping_factor)
        pages = list(probs.keys())
        poids = list(probs.values())
        page_aleatoire = random.choices(pages, weights=poids, k=1)[0]

    # Normaliser les compteurs
    for page in compteur:
        compteur[page] /= n

    return compteur





def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    N = len(corpus)
    PR = {page: 1 / N for page in corpus}

    while True:
        New_PR = {}
        for p in corpus:
            New_PR[p] = (1 - damping_factor) / N
            for i in corpus:
                if p in corpus[i]:  # si la page i pointe vers p
                    New_PR[p] += damping_factor * (PR[i] / len(corpus[i]))
                if len(corpus[i]) == 0:  # si la page i n’a pas de lien sortant
                    New_PR[p] += damping_factor * (PR[i] / N)

        # Vérifier convergence
        diff = max(abs(New_PR[page] - PR[page]) for page in corpus)
        if diff < 0.001:
            break
        PR = New_PR

    return PR


if __name__ == "__main__":
    main()
