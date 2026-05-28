KV Caching: ELI5
Imagine you're reading a book out loud to a friend, one word at a time.

Every time you say a new word, the transformer asks: "How does this new word relate to every word I've already said?" To answer that, it needs to remember something about each past word — specifically two things called Keys (K) and Values (V).

The problem without caching:
Every time you add a new word, the model recomputes K and V for ALL the previous words from scratch. That's like re-reading the entire book from page 1 every time you say one new word. Wasteful!

The fix — KV caching:
Once you've computed K and V for a word, they never change. So just save them in a cache (a notepad). Next token? Look at the notepad for old words, only compute K/V for the new word.

