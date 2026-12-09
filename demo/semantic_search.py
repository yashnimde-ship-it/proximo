"""Semantic search demo for Proximo.

This shows Proximo's HNSW index doing a real job: finding customer-
support FAQ snippets by *meaning*, not by matching words. A basic
keyword search is run alongside it on every query so you can see the
difference directly - keyword search fails on paraphrases (e.g. "how
do I get my money back" sharing zero words with the refund policy
snippet that answers it), while semantic search finds them anyway
because the sentence embeddings land near each other in vector space.

How to run:
    pip install -r requirements-demo.txt
    python demo/semantic_search.py

Then type a question (or press Enter to try one of the suggested
examples) and compare the two result lists. Type 'quit' to exit.
"""

import os
import re
import sys

# Let this script find src/hnsw.py regardless of where it's run from,
# using the dotted "src.hnsw" form (unlike the tests, which add src/
# itself to the path) - project root goes on sys.path instead.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sentence_transformers import SentenceTransformer

from src.hnsw import HNSW

# ----------------------------------------------------------------------
# The FAQ corpus: ~30 short customer-support snippets across a handful
# of common topics. Several are deliberately phrased with NO word
# overlap with the natural way someone would ask about them (e.g. the
# refund snippets below never say "money" or "back", and the
# cancellation snippets avoid "cancel"/"subscription") - that's what
# makes the keyword-vs-semantic contrast visible later.
# ----------------------------------------------------------------------
CORPUS = [
    "To reset your password, click 'Forgot password' on the login page and follow the link sent to your email.",
    "If you're unhappy with your purchase, we will reimburse you in full within 5-7 business days of receiving the returned item.",
    "Standard shipping typically takes 3-5 business days within the continental US.",
    "Expedited shipping delivers your order in 1-2 business days for an additional fee.",
    "You can permanently close your account from the Settings > Privacy page; this action cannot be undone.",
    "To update the card on file, go to Billing > Payment Methods and select 'Add new card'.",
    "Track your order's current location and estimated delivery date from the 'My Orders' page.",
    "To stop future billing on a recurring plan, go to Subscription settings and select 'End membership'.",
    "Our support team is available 24/7 via live chat, or you can email help@example.com.",
    "We accept returns within 30 days of purchase for a full refund, provided the item is unused.",
    "Forgot your login credentials? Use the account recovery form to set a new password.",
    "International orders may take 7-14 business days to arrive, depending on customs processing.",
    "Deleting your account will remove all saved data, order history, and preferences permanently.",
    "Update your billing details anytime under Account > Payment Information.",
    "Once shipped, you'll receive a tracking number by email to monitor your package.",
    "Members can pause or end their subscription at any time from the Membership tab.",
    "Reach our customer care team by phone, email, or the in-app chat widget.",
    "Unsatisfied customers can request their payment back, minus any applicable restocking fee.",
    "Two-factor authentication adds an extra layer of security when logging into your account.",
    "Same-day delivery is available in select cities for orders placed before noon.",
    "Closing your account is permanent and will cancel any active subscriptions automatically.",
    "Switch your saved credit card by visiting the Payment Methods section in your profile.",
    "Enter your order number on the tracking page to see real-time shipment status.",
    "To end your monthly plan, navigate to Billing and choose 'Cancel Membership'.",
    "For urgent issues, our phone support line is open Monday through Friday, 9am-6pm.",
    "Items damaged during shipping are eligible for a full replacement or reimbursement.",
    "If you can't access your email, contact support to verify your identity and reset credentials.",
    "Delivery estimates vary by region and may be affected by holidays or weather.",
    "You can request account deletion by emailing privacy@example.com with your account details.",
    "Gift cards and store credit cannot be exchanged for cash but can be used toward any future order.",
]

# Example queries to suggest at startup. The first is the showcase case:
# it shares zero words with the refund snippets that actually answer it.
EXAMPLE_QUERIES = [
    "how do I get my money back",
    "I forgot my password and can't log in",
    "when will my order arrive",
]

# A small stopword list so the "basic keyword search" below compares
# actual content words (refund, password, shipping...) instead of
# trivially matching on "the", "to", "my", and so on in almost every
# query and every snippet.
STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "is",
    "are", "do", "does", "did", "how", "can", "i", "my", "me", "you",
    "your", "it", "this", "that", "be", "will", "was", "were", "with",
    "from", "by", "at", "as", "if", "so", "not", "no", "yes", "get",
    "got", "want", "need", "please", "help", "when",
}


def tokenize(text):
    """Lowercase and split into words, dropping stopwords - used by the
    keyword search below to compare "real" content words only."""
    words = re.findall(r"[a-z']+", text.lower())
    return {w for w in words if w not in STOPWORDS}


def keyword_search(query, corpus, max_results=5):
    """The obvious, naive baseline: does this snippet share at least one
    (non-stopword) word with the query? No understanding of meaning at
    all - "reimburse" and "money back" are just unrelated strings to
    this function, even though a human reads them as the same thing.

    Returns a list of (snippet, matched_words) for every snippet that
    shares at least one word with the query, most-overlap first.
    """
    query_words = tokenize(query)
    matches = []
    for snippet in corpus:
        overlap = query_words & tokenize(snippet)
        if overlap:
            matches.append((snippet, overlap))
    matches.sort(key=lambda pair: len(pair[1]), reverse=True)
    return matches[:max_results]


def build_index(model, corpus):
    """Embed every snippet and load it into a Proximo HNSW index, using
    the snippet text itself as the label so results are readable
    directly."""
    index = HNSW()
    embeddings = model.encode(corpus, convert_to_numpy=True, show_progress_bar=False)
    for snippet, vector in zip(corpus, embeddings):
        index.add(vector, snippet)
    return index


def print_keyword_results(results):
    if not results:
        print("  (no snippets share a keyword with this query)")
        return
    for snippet, matched_words in results:
        print(f"  [matched: {', '.join(sorted(matched_words))}]")
        print(f"    {snippet}")


def print_semantic_results(results):
    for label, distance in results:
        print(f"  (distance={distance:.3f})")
        print(f"    {label}")


def main():
    print("Loading sentence-transformers model 'all-MiniLM-L6-v2'...")
    # First run downloads the model (~80MB) from Hugging Face and caches
    # it locally - every run after that loads instantly from disk. This
    # model is small enough to run comfortably on CPU; no GPU needed.
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Embedding {len(CORPUS)} FAQ snippets and building the Proximo index...")
    index = build_index(model, CORPUS)
    print(f"Index built - {index.size()} snippets loaded.\n")

    print("Try a question, or press Enter to use one of these examples:")
    for example in EXAMPLE_QUERIES:
        print(f'  - "{example}"')
    print("Type 'quit' to exit.\n")

    while True:
        query = input("query> ").strip()
        if query.lower() == "quit":
            break
        if not query:
            query = EXAMPLE_QUERIES[0]
            print(f'(using example: "{query}")')

        print("\n--- Keyword search (word overlap only) ---")
        print_keyword_results(keyword_search(query, CORPUS))

        print("\n--- Proximo semantic search (HNSW, top 5) ---")
        query_vector = model.encode([query], convert_to_numpy=True)[0]
        print_semantic_results(index.search(query_vector, k=5))

        print()


if __name__ == "__main__":
    main()
