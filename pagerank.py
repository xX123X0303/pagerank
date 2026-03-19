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
    corpus = {
        "1.html": {"2.html", "3.html"},
        "2.html": {"3.html"},
        "3.html": {"2.html"}
    }
    print(transition_model(corpus, "1.html", 0.85))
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
    links = corpus[page] or set(corpus.keys())
    n_link = len(links)

    distribution = {}

    for pg in corpus:
        distribution[pg] = (1 - damping_factor) / N

        if pg in links:
            distribution[pg] += damping_factor / n_link
    return distribution

def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """

    counts = {}
    for page in corpus:
        counts[page] = 0

    page = random.choice(list(corpus.keys()))
    counts[page] += 1

    for _ in range(1, n):
        prob = transition_model(corpus, page, damping_factor)

        pages = list(prob.keys())
        weights = list(prob.values())

        page = random.choices(pages, weights=weights, k=1)[0]
        counts[page] += 1

    pagerank = {}
    for page in counts:
        pagerank[page] = counts[page] / n

    return pagerank


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """

    N = len(corpus)

    # start with equal rank
    ranks = {}
    for page in corpus:
        ranks[page] = 1 / N

    while True:

        new_ranks = {}

        for page in corpus:

            total = 0

            for other in corpus:

                links = corpus[other]

                # if no links → link to all
                if len(links) == 0:
                    links = corpus.keys()

                if page in links:
                    total += ranks[other] / len(links)

            new_ranks[page] = (1 - damping_factor) / N + damping_factor * total

        # check difference
        done = True
        for page in ranks:
            if abs(new_ranks[page] - ranks[page]) > 0.001:
                done = False

        ranks = new_ranks

        if done:
            break

    return ranks



if __name__ == "__main__":
    main()
