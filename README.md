# Learning RAG and the Lifecycle of a RAG Pipeline again while building a simple RAG search engine and an app around it.

## Structure

- `cli/`: contains the keyword search cli tool
- `docs/`: contains the documentation

# Lifecycle

1. ## Preprocessing:

In this step, we start with the raw data. Relative to my application, I started witb doing some simple search on the movie database. I simply take the query from the user and then do a walk through all the movies in the database. If any movie contains the search term, I add it to the result. This might be the use case for applications where identifying exact matches are important, but sometimes, we want to simulate user intent. This is where the idea of tokenization comes in.

- Tokenization: In this step, we break down the text into smaller units called tokens.

- Normalization: In this step, we normalize the text by converting it to lowercase and removing punctuation.

- Stop words removal: In this step, we remove stop words from the text.

- Stemming: In this step, we stem the text by reducing it to its root form.

All of this taken together form the core of the preprocessing stage of a RAG pipeline.

2. ## Indexing

Indexing is a way of mapping words to documents. In a naive search, we might go through all the movies and check if the search term is in the title. This is inefficient, so we create an index that maps words to the documents that contain them. For example, if we have a movie database with the following movies:

```
1. The Matrix
2. The Godfather
3. The Dark Knight
```

An index would look like this:

```
"The": [1, 2, 3],
"Matrix": [1],
"Godfather": [2],
"Dark": [3],
"Knight": [3]
```

Now, if a user searches for "Matrix", we can quickly find the document that contains the word "Matrix" by looking it up in the index. This is much more efficient than going through all the movies and checking if the search term is in the title. This is the whole idea underpining an inverted index. Simply put, an inverted index is a data structure that maps words to the documents that contain them. There's many types of indices and depending on the application, one might be better than another. A more sophisticated way to do this would be to use TF-IDF (Term Frequency-Inverse Document Frequency), which is a numerical statistic that is used to reflect how important a word is to a document in a collection or corpus. With TF-IDF, we're doing the same thing, but not only do we care if a word is in a document, we are also concerned with the frequency of the word in the document and the rarity of the word across the corpus (where corpus is the whole collection of documents. Here's an analogy to make things more concrete for my potential readers, let's assume we have a novel that's about 50 pages long. Per page, we want to create an index of words that appear on that page. After creating that index, we would then obtain the frequency of the words on the page. We'd do this for all 50 pages, and then we would see how for each word, it happens to be distributed across the 50 pages. If a word is very common in a page, but rare across the entire book, then it's likely to be an important word in that page. Conversely, if a word is very common across all 50 pages, then it's likely to be a stop word and thus not very important for the purposes of retrieval.) A better way would be to use the BM25 algorithm, which is a ranking function used by search engines to estimate the relevance of documents to a given search query. (It's an improvement over TF-IDF that takes into account document length and term frequency normalization.) In simpler terms, it is simply: ${\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\bar{d}}\right)}}$

The piece I've built so far is the $\text{IDF}(q_i)$ term inside that sum: BM25's **inverse document frequency** for a single query term $q_i$. Its formula is:

$\text{IDF}(q_i) = \log\!\left(\frac{N - df(q_i) + 0.5}{df(q_i) + 0.5} + 1\right)$

where:

- **$N$** — the total number of documents in the corpus (in my code, `len(self.docmap)`).
- **$df(q_i)$** — the _document frequency_ of $q_i$: the number of documents that contain the term (in my code, `len(self.get_documents(q_i))`). This counts _documents_, not how many times the word occurs.
- **$0.5$** — smoothing constants in the numerator and denominator, so we never divide by zero and the ratio stays well-behaved for both rare and common terms.
- **$+\,1$ inside the log** — keeps the IDF from ever going negative, even for a term that appears in more than half the documents (plain BM25 IDF without it can go negative).

The intuition: a term in _few_ documents gets a _high_ IDF (it's discriminating), and a term in _most_ documents gets a _low_ IDF (it's close to a stop word).

### Walking a sample through the pipeline

Let me make this concrete with a tiny corpus of three movies, each a title plus a one-line description (exactly what my `build` step concatenates):

```
1. "The Lion King"   — "A young lion runs from danger."
2. "King Kong"       — "A giant ape runs through the city."
3. "The Dark Knight" — "A masked hero fights crime."
```

Say the user searches for: **`the lion`**.

**Step 1 — Preprocessing (the same path for documents and the query).** For each document I concatenate title + description, then normalize, tokenize, drop stop words, and stem. For document 1, `"The Lion King A young lion runs from danger."` becomes:

```
lowercase + strip punctuation -> "the lion king a young lion runs from danger"
split                         -> [the, lion, king, a, young, lion, runs, from, danger]
drop stop words (the, a, from)-> [lion, king, young, lion, runs, danger]
stem (runs -> run)            -> [lion, king, young, lion, run, danger]
```

Doing the same for all three gives these token lists (note `city` stems to `citi` — a quirk of the Porter stemmer, which trims to a root that isn't always a real word):

```
doc 1 -> [lion, king, young, lion, run, danger]
doc 2 -> [king, kong, giant, ape, run, citi]
doc 3 -> [dark, knight, mask, hero, fight, crime]
```

**Step 2 — Indexing.** From those tokens I build the three structures my `InvertedIndex` holds.

`index` (token -> set of document IDs that contain it):

```
lion -> {1}       king -> {1, 2}    young -> {1}
run  -> {1, 2}    danger -> {1}     kong -> {2}
giant-> {2}       ape -> {2}        citi -> {2}
dark -> {3}       knight -> {3}     mask -> {3}
hero -> {3}       fight -> {3}      crime -> {3}
```

`docmap` (document ID -> the full movie object), so an ID like `1` can be turned back into "The Lion King":

```
1 -> {"id": 1, "title": "The Lion King", ...}
2 -> {"id": 2, "title": "King Kong", ...}
3 -> {"id": 3, "title": "The Dark Knight", ...}
```

`term_frequencies` (document ID -> count of each token _within that document_) — note `lion` appears twice in doc 1:

```
1 -> {lion: 2, king: 1, young: 1, run: 1, danger: 1}
2 -> {king: 1, kong: 1, giant: 1, ape: 1, run: 1, citi: 1}
3 -> {dark: 1, knight: 1, mask: 1, hero: 1, fight: 1, crime: 1}
```

**Step 3 — The query runs through the same preprocessing.** `the lion` -> `[the, lion]` -> drop `the` -> `[lion]` -> stem -> `lion`. So the query reduces to the single token `lion`.

**Step 4 — BM25 IDF of the query term.** Now I plug into the formula. There are $N = 3$ documents, and `lion` appears in only one, so $df = 1$:

$\text{IDF}(\text{lion}) = \log\!\left(\frac{3 - 1 + 0.5}{1 + 0.5} + 1\right) = \log\!\left(\frac{2.5}{1.5} + 1\right) = \log(2.667) \approx 0.98$

Compare that with a common term like `king`, which is in two of the three documents ($df = 2$):

$\text{IDF}(\text{king}) = \log\!\left(\frac{3 - 2 + 0.5}{2 + 0.5} + 1\right) = \log\!\left(\frac{1.5}{2.5} + 1\right) = \log(1.6) \approx 0.47$

So the rarer term `lion` (0.98) outscores the common term `king` (0.47) — exactly the behaviour we want from IDF.

That gives me the IDF half of each term's score. The other half is the **term-frequency component**, and this is where BM25 does something cleverer than plain TF-IDF: it _saturates_ the count and _normalizes_ it by document length. I've implemented both, so let me keep walking the same example through them.

**Step 5 — Term frequency saturation.** With plain TF-IDF, a word that appears 10 times counts 10× as much as a word that appears once. That's rarely what I actually want: once a movie's description is clearly _about_ lions, the 8th mention of "lion" tells me very little more than the 2nd did. BM25 models this with a _saturating_ term frequency:

$\text{tf}_{\text{BM25}} = \frac{f \cdot (k_1 + 1)}{f + k_1}$

where $f$ is the raw term frequency (my `get_tf`) and $k_1$ is a tuning knob (I default it to `BM25_K1 = 1.5`). The shape is the whole point it climbs fast for the first few occurrences, then flattens toward a ceiling of $k_1 + 1$. NOTE: I chose 1.5 because conventionally, it works best in practice.

| raw $f$ | saturated tf ($k_1 = 1.5$)    |
| ------- | ----------------------------- |
| 1       | 1.00                          |
| 2       | 1.43                          |
| 5       | 1.92                          |
| 10      | 2.17                          |
| ∞       | 2.50 (the ceiling, $k_1 + 1$) |

In my toy corpus, `lion` occurs twice in document 1 ($f = 2$), which saturates to:

$$\frac{2 \cdot (1.5 + 1)}{2 + 1.5} = \frac{5}{3.5} \approx 1.43$$

$k_1$ controls _how fast_ diminishing returns kick in: a smaller $k_1$ saturates sooner (frequency barely matters past the first hit), a larger $k_1$ keeps rewarding repeats for longer.

**Step 6 — Document length normalization.** There's still a bias to fix. A long document has more room to mention "lion" a few times just by being long, not because it's more _about_ lions. BM25 corrects for this by comparing a document's length to the corpus average, through a second knob $b$ (I default it to `BM25_B = 0.75`), folded into the denominator:

$$\text{tf}_{\text{BM25}} = \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot \left(1 - b + b \cdot \dfrac{|D|}{\bar{d}}\right)}$$

where $|D|$ is this document's length in tokens (my `doc_lengths[doc_id]`) and $\bar{d}$ is the average document length across the corpus (my private `__get_avg_doc_length`). The bracketed factor is the normalizer:

- If the document is exactly average length, $|D| / \bar{d} = 1$ and the factor is $1$ — no change.
- A _longer_-than-average document makes the factor $> 1$, inflating the denominator and _dragging the score down_.
- A _shorter_-than-average document makes it $< 1$, _lifting the score up_.
- $b$ sets how strongly this applies: $b = 0$ turns normalization off entirely, $b = 1$ applies it fully.

My toy corpus is a poor place to show this off, because all three documents happen to be 6 tokens long — so $|D| / \bar{d} = 1$ everywhere and the factor does nothing. The effect shows up on the real 5000-movie index. Take the movie _Brave_ (id `4651`): it's a short entry at 142 tokens against a corpus average of ~486, so it sits well below average. Watching its `bm25tf` score for the token `merida` (raw $f = 6$) as I turn $b$ up:

| $b$            | length factor | `bm25tf` |
| -------------- | ------------- | -------- |
| 0 (off)        | 1.000         | 2.00     |
| 0.75 (default) | 0.469         | 2.24     |
| 1 (full)       | 0.292         | 2.33     |

The more I let normalization act, the more this _short_ document is rewarded for mentioning `merida` six times — which is right, because six hits in 142 tokens is a far stronger signal than six hits in a 1000-token synopsis would be.

**Putting it together.** The full score for a query is then simple: for each query token, multiply its saturated-and-normalized term frequency by its BM25 IDF, and sum those products over the query:

$$\text{score}(D, Q) = \sum_{q_i \in Q} \text{tf}_{\text{BM25}}(q_i, D) \cdot \text{IDF}(q_i)$$

That sum is what my `bm25_search` method computes for every candidate document before sorting by score and returning the top matches — exposed as the `bm25search` CLI command. With that, the keyword-search half of the engine is done; the next stage is semantic search with embeddings.

3. ## Semantic Search:

For this search type, we turn our attention to embedding models which do a lot of the preprocessing work which we'd normally do for the keyword search which we did earlier. An sentence transformer, turns text into an embedding. An embedding is just a way of representing words as an array of numbers. If you're like me and you've taken any college level introductry class, you might think of Vectors, and boyy, you're not wrong. That's exactly what the embeddings are. When we convert our text to embeddings, we could start to do some operations on the vectors to combine information or subtract information. For example, if we want to find funny movies by Kevin hart, intuitively, what happens, is that that search query is broken into tokens like in the Keyword search which we implemented some days back, and then each token gets added to each other. More concretely:

```
DISCLAIMER: This is just an example. I'm making these vectors all up.

Kevin Hart: [0.0, 0.3, 0.5]
funny movies: [0.7, 0.4, 0.2]

Now with those vectors, we just add them up:

funny movies by Kevin Hart: [0.7, 0.7, 0.7] **(I swear, it's by coincidence these numbers all came out to be 0.7. I wasn't thinking when I choose the floating point numbers here. Wow!!!)**


And if we want funny movies by anyone else but not Kevin Hart, that's simply a subtraction operation.

funny movies not by Kevin Hart: [0.7, 0.1, 0.3]

```

The process is quite straight forward, take your text corpus and make it into an embedding, and then take the user sends and also make that into an embedding. Once you have both embeddings, which must be encoded using the same model or else their mathematical space is incompatible and you get incorrect matches when you try to run the cosine similarity calculation on both embeddings. So we loop through each of the embedding vector for each word in our corpus and then compute the similarity score with the vector embedding representing the user query. We collect those into an array and then we can return the top matches from the sorted array/max heap. However the fact that we have to compare the user query embedding vector with every vector embedding in the corpus results in the problem of latency. It increases latency, so to combat that one of the things which we do is Locality Sensitive Hashing (LSH). It is this idea of grouping similar vectors in our text corpus into buckets using special hash functions. Then when the user queries, we take their query, convert into an embedding, use that same hash function on the query embedding and then we're able to find what bucket contains queries most similar to our query and then run a cosine similary comparison with the query vector and every other vector in that bucket so that we can return our top k matches. Now this reduces accuracy. In ML terms, this would be "recall". So it reduces recall. What this means practically is that there could be a bucket which also contains some close matches to our embedding just in a bucket next to the bucket which the query fell in, and we miss those documents corresponding to those embeddings. So one thing which we can do to combat this, is to have several hash functions to create multiple buckets, and then we can use those hash functions each time on the query to find several bucket which that query vector could potentially fall in which we might have missed, take the results from each of those buckets, aggregate them and send them. The tradeoff which we make here is that for the recall which we get, we spend more time and extra memory.

Now we introduce Vector databases. These vector database use special indexing techniques to accelerate similarity search and help us escape the fault of maxing out the RAM on our computer because they store information on disk. Furthermore using a vector database also gives us the added advantage of a distributed architecture. Some of the popular vector databases include: PGVector, sqlite-vec, LanceDB, and Weaviate.

4. ## Chunking

- Explain the idea of chunking.
- Discuss chunking approaches: Fixed size chunking, chunk overlap (with a 20% rule), semantic chunking which is a type of chunking that respects natural language structure like sentences and paragraphs. Each chunk contains complete thoughts as the author organized them. Here we splits at natural breaks like sentences or paragraphs. Something cool which we can do is combine chunk overlap with semantic chunking to get the added benefit of context continuity and meaning. Even with semantic chunking, there are still issues because human text is filled with infinite number of edge cases and writing code for every single one of them cann be overly tasking. Researchers made an improvement on the Semantic search, proposing COLBERT (pronounced cole-bear) which represents a document as many contextual embeddings instead of one embedding for the whole document. ColBERT is an example of multi-vector retrieval (MVR), where a document or chunk is represented by multiple vectors, such as one per token, rather than a single vector per chunk. Now the tradeoff with this approach is that it consumes space and compute because each chunk/document has to store many vectors. Late chunking is also another advanced technique to deal with the earlier problem. In this technique, the embedding model runs over the full test document then create chunk embeddings based on token embeddings that already saw the broader context. Each chunk carries more meaningful context because the model has seen how its words fit into the larger document.

5. ## Hybrid Search
   The idea of hybrid search is combining Keyword search with Semantic search to get more precise results.

- Score normalization: This is for if we wanted to combine semantic search with BM25 (our inverted text document) search algorithm. We would do this because we can't directly compare BM25 and semantic scores because they're on different scales. An example of this technique is:
  - Min Max Normalization (Procedure):
    - Start with the list of scores
    - Find the mininimum and maximum score
    - For each of the scores, calculate its normalized values: (score - min_score)/ (max_score - min_score)

    After all of these, we do a weighted combination, using this formula:

    ```
    def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score
    ```

  - Reciprocal Rank Fusion: this is an even better way of combining both semantic search score with bm25 score. How it achieves this is by skipping scores entirely. Here we use rank which is just a position in the list. The reciprocal rank function score is calculated using this formula:

  ```
  def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)
  ```

  NOTE: The k parameter (a constant) controls how much more weight we give to higher-ranked results vs. lower-ranked ones.

6. ## Re-ranking

**We use the user's query to retrieve movies first. Then we use that same query again to score and reorder the movies we retrieved.** That's the sequence I need to keep in mind when thinking about re-ranking.

First, what do I mean by a *document* here? In my application, it's a movie record from `data/movies.json`, containing an ID, a title, and a description. These records already exist in my dataset. The search finds relevant records, and the re-ranking step takes a closer look at some of those results.

Let's walk through an example. The user searches for **`family movie about bears in the woods`** and asks for 3 results.

**Step 1: Retrieve candidates using the query.** I pass that query to `rrf_search`. BM25 searches for matching words in the indexed movie titles and descriptions. Semantic search converts the same query into an embedding and compares it with the movie chunk embeddings. Each chunk is associated with a movie, and my semantic search uses each movie's best chunk score to rank the movies. RRF then combines the BM25 and semantic rankings by movie ID.

So the movies at this point were already found using the user's query. Their titles and descriptions come from the original movie records. If re-ranking is enabled, I take up to `5 * limit` candidates from this RRF list. For 3 final results, that gives me up to 15 movies to examine more carefully.

**Step 2: Score those candidates against the same query.** This is where `rerank_individual` comes in. For each of the 15 movies, I send the LLM the query, the movie's title, and its full description. When I say I'm "combining the document with the query," I simply mean putting those pieces of text together in the same prompt. For example, using a made-up movie:

```text
Query: "family movie about bears in the woods"
Movie: Forest Terror - A bear hunts a group of campers in a remote forest.

Consider direct relevance, user intent, and content appropriateness.
How well does this movie match the query?
Rate 0-10. Output only the number.
```

Now, that movie could have appeared in the initial results because it matches words and concepts like *bear* and *woods*. But the user also said *family movie*. That part matters! By reading the query alongside the movie's description, the LLM can judge that a horror movie about campers being attacked is a poor fit for the whole request. An animated adventure about a bear family in the woods could receive a higher score, even if it appeared further down the RRF list.

This is called *individual* re-ranking because I make one LLM call per movie. The query stays the same across those calls; the movie title and description change. The model returns one score from 0 to 10 for each movie. My code then sorts the candidates by those new scores and returns the top 3. The model receives the full description, even though I only print the first 100 characters in the terminal.

Here's the flow in my code:

```text
User's query
    -> BM25 and semantic search use the query to find movies
    -> RRF combines their rankings
    -> Take up to 15 candidate movies
    -> Send the same query + one movie's title and description to the LLM
       Repeat for each candidate
    -> Sort the movies by their LLM scores
    -> Return the top 3
```

If I use `--enhance`, the enhanced query becomes the query used for both retrieval and re-ranking. The two stages still follow the same sequence.

**Re-ranking changes the order of movies already retrieved; it doesn't retrieve new movies.** This explains why I collect more candidates than I plan to return. If I only gave the LLM the first 3 movies, it could only rearrange those 3. Taking 15 gives a good match at position 8 a chance to move into the final results. But if the right movie never makes that shortlist, re-ranking can't bring it back.

I also keep the original RRF score and the BM25 and semantic ranks attached to each movie. They help me see how it reached the shortlist. The final order comes from the new LLM score; I don't add that score to the RRF score. If two movies get the same LLM score, they keep their order from the RRF results.

The tradeoff is the extra time and model calls. For 15 candidates, I make 15 separate requests and pause for 3 seconds between them to reduce the chance of hitting a rate limit. That's 14 pauses, or 42 seconds of waiting, plus the model's response time. This is why I apply this step to a shortlist. And the LLM's score is still a judgment, so I'd need to compare results on real queries to check whether this extra step actually improves my search.
